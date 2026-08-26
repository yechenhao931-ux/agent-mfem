// case3 参考解: 2D 矩形钢板, 突然两侧定温的瞬态导热。
//
// 独立于 agent-mfem 的 render.py 手写(共用代码会让渲染器 bug 在 mfem-agent 一侧抵消、
// 却不在自由写码 agent 一侧抵消)。Backward Euler 从头实现, 不 include 项目任何模块。
//
// 物理: 0.2×0.1 m 矩形, 钢 k=50 ρ=7850 c=460, 初温 20℃。左(x=0)定温 100℃、
//       右(x=0.2)定温 0℃、上下绝热, 无源。求 t=300 s 的温度场。
//
// 这个构型沿 x 一维可约(上下绝热 ⟹ 与 y 无关), 有精确 Fourier 级数解:
//   T(x,t) = T_ss(x) + Σ_n B_n sin(nπx/L) exp(-α(nπ/L)² t),  T_ss = 100(1-x/L)
// 但级数解只放在 check_analytic.py 里独立核验, 本程序不 import 它 —— 内部只做廉价自检
// (Dirichlet 是否满足、最大值原理 T∈[0,100]、无非有限值), 严格的解析比对交给那个脚本。
//
// 编译:
//   M=/Users/ych/Desktop/GraduationProject/mfem-4.8
//   c++ -std=c++11 -O3 -DNDEBUG -I $M/build -I $M reference.cpp $M/build/libmfem.a -o reference
// 用法:
//   ./reference                         // 200×100, dt=0.5, order 2 → ref.mesh/ref.gf/ref.meta
//   ./reference -nx 100 -ny 50 -dt 2    // 收敛研究扫参
//   ./reference -o coarse               // 换输出前缀

#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

using namespace std;
using namespace mfem;

// MakeCartesian2D 的边界属性约定(独立写死, 不引 faces.py): bottom=1 right=2 top=3 left=4
static const int BDR_RIGHT = 2, BDR_LEFT = 4;

static const double K_COND = 50.0, RHO = 7850.0, C_HEAT = 460.0;
static const double LX = 0.2, LY = 0.1;
static const double T0 = 20.0, T_LEFT = 100.0, T_RIGHT = 0.0;

int main(int argc, char *argv[])
{
   const char *out = "ref";
   int nx = 200, ny = 100, order = 2;
   double dt = 0.5, t_final = 300.0, rel_tol = 1e-12;
   int max_iter = 5000;

   OptionsParser args(argc, argv);
   args.AddOption(&out, "-o", "--out", "输出前缀 (<前缀>.mesh/.gf/.meta)");
   args.AddOption(&nx, "-nx", "--nx", "x 方向单元数");
   args.AddOption(&ny, "-ny", "--ny", "y 方向单元数");
   args.AddOption(&order, "-ord", "--order", "H1 阶次");
   args.AddOption(&dt, "-dt", "--dt", "时间步长 (s)");
   args.AddOption(&t_final, "-te", "--t-end", "终止时刻 (s)");
   args.AddOption(&rel_tol, "-t", "--tol", "CG 相对容差 (CGSolver 语义: 范数比)");
   args.AddOption(&max_iter, "-i", "--max-iter", "CG 最大迭代");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   Mesh mesh = Mesh::MakeCartesian2D(nx, ny, Element::QUADRILATERAL, false, LX, LY);
   const int dim = mesh.Dimension();

   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);
   const int nsteps = (int)(t_final / dt + 0.5);
   cout << "网格 " << nx << "×" << ny << "  自由度 " << fespace.GetTrueVSize()
        << "  阶次 " << order << "  dt " << dt << "  步数 " << nsteps
        << "  t_end " << (nsteps * dt) << " s" << endl;

   // ---------- 本质边界: 左右两面定温; 上下绝热是自然边界, 什么都不做 ----------
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[BDR_LEFT - 1] = 1;
   ess_bdr[BDR_RIGHT - 1] = 1;
   Array<int> ess_tdof;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   // 定常 Dirichlet 提升 Td: 左 100 / 右 0, 内部 0。时间无关, 只投影一次。
   GridFunction Td(&fespace);
   Td = 0.0;
   {
      Array<int> mk(mesh.bdr_attributes.Max()); mk = 0; mk[BDR_LEFT - 1] = 1;
      ConstantCoefficient v(T_LEFT); Td.ProjectBdrCoefficient(v, mk);
   }
   {
      Array<int> mk(mesh.bdr_attributes.Max()); mk = 0; mk[BDR_RIGHT - 1] = 1;
      ConstantCoefficient v(T_RIGHT); Td.ProjectBdrCoefficient(v, mk);
   }

   // ---------- 质量 M = ∫ρc u v, 刚度 K = ∫k∇u·∇v ----------
   ConstantCoefficient rhoc(RHO * C_HEAT), kcoef(K_COND);
   BilinearForm Mform(&fespace);
   Mform.AddDomainIntegrator(new MassIntegrator(rhoc));
   Mform.Assemble(); Mform.Finalize();
   BilinearForm Kform(&fespace);
   Kform.AddDomainIntegrator(new DiffusionIntegrator(kcoef));
   Kform.Assemble(); Kform.Finalize();

   // 隐式算子 S = M + dt·K, 消去本质自由度
   BilinearForm Sform(&fespace);
   Sform.AddDomainIntegrator(new MassIntegrator(rhoc));
   ProductCoefficient kdt(dt, kcoef);
   Sform.AddDomainIntegrator(new DiffusionIntegrator(kdt));
   Sform.Assemble();
   SparseMatrix Smat;
   Sform.FormSystemMatrix(ess_tdof, Smat);

   // BE 用 w = T − Td 求解(w ≡ 0 在本质自由度): (M+dtK) w^{n+1} = M w^n + dt·g,
   // g = −K·Td (无源)。等价于全量 (M+dtK)T^{n+1} = M T^n, T 在边界固定为 Td。
   Vector g(fespace.GetTrueVSize()), KTd(fespace.GetTrueVSize());
   Kform.SpMat().Mult(Td, KTd);
   g = 0.0; g -= KTd;                       // g = −K·Td
   GridFunction w(&fespace);
   w = T0; w -= Td;                          // 初值 T=T0 均匀 ⟹ w^0 = T0 − Td
   for (int i = 0; i < ess_tdof.Size(); ++i) { w(ess_tdof[i]) = 0.0; }

   GSSmoother prec(Smat);
   CGSolver cg;
   cg.SetOperator(Smat);
   cg.SetPreconditioner(prec);
   cg.SetRelTol(rel_tol);
   cg.SetMaxIter(max_iter);
   cg.SetPrintLevel(0);

   Vector r(w.Size()), Mw(w.Size());
   bool ok = true;
   for (int n = 1; n <= nsteps; ++n)
   {
      Mform.SpMat().Mult(w, Mw);
      r = Mw; r.Add(dt, g);
      for (int i = 0; i < ess_tdof.Size(); ++i) { r(ess_tdof[i]) = 0.0; }
      cg.Mult(r, w);
      if (!cg.GetConverged()) { ok = false; }
   }
   GridFunction T(&fespace);
   T = w; T += Td;

   if (!ok) { cerr << "✗ 某步 CG 未收敛 —— 参考解不可用" << endl; return 3; }

   // ---------- 廉价自检(严格解析比对在 check_analytic.py) ----------
   cout << "\n[自检]" << endl;
   const double tmin = T.Min(), tmax = T.Max();
   printf("  T 范围            [%.6f, %.6f] ℃\n", tmin, tmax);
   printf("  非有限值个数      %d\n", T.CheckFinite());
   // 最大值原理: 初温 20, 边界 0/100, 无源 ⟹ T∈[0,100]。越界即有 bug。
   bool self_ok = (T.CheckFinite() == 0) && (tmin > -1e-6) && (tmax < 100.0 + 1e-6);
   cout << "  自检结论          " << (self_ok ? "通过(范围/有限性)" : "✗ 越界或非有限") << endl;
   if (!self_ok) { cerr << "✗ 自检失败" << endl; return 4; }

   // ---------- 落盘 + 时间守卫的 .meta 边车 ----------
   const string p(out);
   mesh.Save((p + ".mesh").c_str(), 17);
   { ofstream gf((p + ".gf").c_str()); gf.precision(17); T.Save(gf); }
   // 手写参考解必须自己写 .meta, 否则比较器的时间守卫会降级成警告。约定用请求的 t_end。
   { ofstream m((p + ".meta").c_str()); m << "problem=transient_heat\n" << "t_end=" << (nsteps * dt) << "\n"; }
   cout << "\n写出   : " << p << ".mesh / " << p << ".gf / " << p << ".meta" << endl;
   return 0;
}
