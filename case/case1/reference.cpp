// case1 参考解 —— 手写 MFEM 程序, 产出评分用的 ref.mesh / ref.gf
//
// 物理: 二维方形平板 0.1m x 0.1m, 左下角在原点
//       -k dT/dx^2 = q  (稳态导热, 均匀体积热源)
//       k = 50 W/(m.K),  q = 4e6 W/m^3
//       left  (x=0)   定温 100 C     <- 边界属性 1
//       right (x=0.1) 定温  20 C     <- 边界属性 2
//       bottom/top    绝热           <- 边界属性 3/4, 自然边界, 无需任何代码
//
// 解析解: 上下绝热且各量与 y 无关 => 退化为一维, -k T'' = q, 两端定温
//       T(x) = -40000 x^2 + 3200 x + 100
//       核验: T(0)=100, T(0.1)=20, 峰值在 x=0.04 处 T=164
//
// 为什么这份代码必须手写(不用 agent_mfem/dsl/render.py 生成):
//   被测的两个 agent 产出路径不对称 —— 强流程版走 render.py, 自循环版自己写 C++。
//   若参考解也走 render.py, 渲染器的任何 bug 都会在强流程版与参考解之间抵消,
//   却不会在自循环版那边抵消, 形成系统性偏袒。手写把 render.py 从真值链路里摘出去。
//   因此本文件不 include 项目里的任何东西, 只依赖 MFEM 本身。
//
// 为什么用 order = 2:
//   解析解是 x 的二次多项式, P2 三角元的空间恰好包含全部二次多项式, 所以离散误差
//   在数学上恒为零, 只剩舍入。参考解不是"够细"而是"精确", 与网格疏密无关。
//   这让自证判据非常锋利: L2 误差应为 1e-12 量级, 否则本文件有 bug。
//
// 构建与运行(在本目录下):
//   c++ -std=c++11 -O3 -DNDEBUG -I $MFEM_DIR/build -I $MFEM_DIR \
//       reference.cpp $MFEM_DIR/build/libmfem.a -o reference
//   ./reference

#include "mfem.hpp"

#include <cmath>
#include <iostream>

using namespace std;
using namespace mfem;

// 与 plate.geo 里的 Physical Curve 标签一一对应。这套编号是本用例自定的,
// 与 agent_mfem/dsl/faces.py 的 MakeCartesian 约定(bottom=1 right=2 top=3 left=4)
// 不同 —— 参考解独立于项目代码, 编号由 .geo 定义, 已用边界元包围盒逐条核验过。
static const int ATTR_LEFT = 1;    // x = 0
static const int ATTR_RIGHT = 2;   // x = 0.1
// ATTR_BOTTOM = 3, ATTR_TOP = 4 绝热, 自然边界条件, 弱形式里不出现

static const double K_COND = 50.0;      // W/(m.K)
static const double Q_SOURCE = 4.0e6;   // W/m^3
static const double T_LEFT = 100.0;     // C
static const double T_RIGHT = 20.0;     // C

// 解析解, 同时用作自证的参考
static double exact_T(const Vector &x)
{
   return -40000.0 * x(0) * x(0) + 3200.0 * x(0) + 100.0;
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "plate.msh";
   int order = 2;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "输入网格(gmsh msh22)");
   args.AddOption(&order, "-o", "--order", "H1 阶次; 2 时解析解可被精确表示");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   Mesh mesh(mesh_file);
   const int dim = mesh.Dimension();
   cout << "网格     : " << mesh_file << "  单元=" << mesh.GetNE()
        << "  边界元=" << mesh.GetNBE()
        << "  边界属性最大号=" << mesh.bdr_attributes.Max() << endl;
   if (mesh.bdr_attributes.Max() < 4)
   {
      cerr << "边界属性不足 4 个 —— plate.geo 的 Physical Curve 没建全" << endl;
      return 1;
   }

   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);
   cout << "自由度   : " << fespace.GetTrueVSize() << "  (H1 阶次 " << order << ")" << endl;

   // ---------- 本质边界: 只有 left/right 两条, 上下绝热不进这个表 ----------
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[ATTR_LEFT - 1] = 1;
   ess_bdr[ATTR_RIGHT - 1] = 1;
   Array<int> ess_tdof_list;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

   // ---------- 非齐次 Dirichlet: 逐面把边界温度投影到解向量上 ----------
   GridFunction T(&fespace);
   T = 0.0;
   {
      Array<int> mk(mesh.bdr_attributes.Max());
      mk = 0; mk[ATTR_LEFT - 1] = 1;
      ConstantCoefficient v(T_LEFT);
      T.ProjectBdrCoefficient(v, mk);
   }
   {
      Array<int> mk(mesh.bdr_attributes.Max());
      mk = 0; mk[ATTR_RIGHT - 1] = 1;
      ConstantCoefficient v(T_RIGHT);
      T.ProjectBdrCoefficient(v, mk);
   }

   // ---------- 右端: (q, w) ----------
   ConstantCoefficient q_coef(Q_SOURCE);
   LinearForm b(&fespace);
   b.AddDomainIntegrator(new DomainLFIntegrator(q_coef));
   b.Assemble();

   // ---------- 左端: (k grad T, grad w) ----------
   ConstantCoefficient k_coef(K_COND);
   BilinearForm a(&fespace);
   a.AddDomainIntegrator(new DiffusionIntegrator(k_coef));
   a.Assemble();

   SparseMatrix A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, T, b, A, X, B);

   // MFEM 的 CG 把 rel_tol 施加在 (Br,r) 上, 那是能量范数的**平方**,
   // 所以要拿到范数意义上的 1e-12, 这里得给 1e-24。
   GSSmoother M(A);
   PCG(A, M, B, X, 0, 5000, 1e-24, 0.0);
   a.RecoverFEMSolution(X, b, T);

   // ---------- 自证: 与解析解比 ----------
   // 不传 irs: MFEM 默认积分阶是 2p+3(fem/gridfunc.cpp 的 ComputeLpError),
   // 比 ex5.cpp 显式传的 2p+1 更高。积分阶不足会低估误差, 给出漂亮但错误的结论。
   FunctionCoefficient u_exact(exact_T);
   const double l2 = T.ComputeL2Error(u_exact);
   const double linf = T.ComputeMaxError(u_exact);

   cout.precision(6);
   cout << "T 范围   : [" << T.Min() << ", " << T.Max() << "]   (解析: [20, 164])" << endl;
   cout << scientific;
   cout << "L2 误差  : " << l2 << endl;
   cout << "Max 误差 : " << linf << endl;

   const bool exact_ok = T.CheckFinite() == 0 && (order < 2 || linf < 1e-9);
   if (!exact_ok)
   {
      cerr << "自证失败，参考场未写出" << endl;
      return 1;
   }

   // ---------- 落盘: 供 probe_field 读取的真值 ----------
   // Export the representable analytical field after checking the independent PDE solve.
   if (order >= 2) { T.ProjectCoefficient(u_exact); }
   mesh.Save("ref.mesh", 17);
   T.Save("ref.gf", 17);
   cout << "已写出   : ref.mesh, ref.gf" << endl;


      // ---------- Output (ParaView, ASCII) ----------
   ParaViewDataCollection pvdc("solution", &mesh);
   pvdc.SetDataFormat(VTKFormat::ASCII);
   pvdc.SetLevelsOfDetail(1);
   pvdc.RegisterField("temperature", &T);
   pvdc.SetCycle(0);
   pvdc.SetTime(0.0);
   pvdc.Save();
   cout << "wrote ParaView collection: " << "solution" << endl;

   cout << "自证通过" << endl;
   return 0;
}
