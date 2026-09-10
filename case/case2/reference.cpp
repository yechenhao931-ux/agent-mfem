// case2 参考解: 0.1m 钢立方体, 内埋两个铜制发热块, 稳态导热。
//
// 本程序**独立于 agent-mfem 的 dsl/render.py** 手写 —— 参考解与被测系统共用代码会让渲染器
// 的 bug 在 mfem-agent 一侧抵消、却不在自由写码 agent 一侧抵消, 造成系统性偏袒。不要 include
// 或参照 faces.py / geo.py 的任何约定; 属性号由 block.geo 自定, 见 reference.md。
//
// 本用例没有解析解, 所以真值就是这个数值解。它必须自己证明自己, 靠三层互相独立的检查:
//
//   ① 属性体积 / 面积 —— block.geo 的物理组绑错是最大风险, 绑错则体积对不上, 立刻退出
//   ② 离散热平衡    —— 纯扩散算子满足 A·1 = 0, 故残差 R = A·T − b 在内部自由度上为零,
//                      在本质边界自由度上之和**精确**等于 −总功率。这不是通量恢复的近似,
//                      是离散层面的恒等式, 只受求解器容差限制
//   ③ 叠加原理      —— -src 选项分别解出 T_a / T_b / T_0, 外部脚本核验 T_ab = T_a+T_b−T_0。
//                      这是唯一能证明"两个源各自位置正确且幅值正确"的检查
//
// 网格(msh4.1 会被 MFEM 误解析, 必须 msh22; lc 越小越细, 参考解用 0.0015):
//   gmsh block.geo -3 -format msh22 -setnumber lc 0.0015 -o block_fine.msh
//
// 编译:
//   M=/Users/ych/Desktop/GraduationProject/mfem-4.8
//   c++ -std=c++11 -O3 -DNDEBUG -I $M/build -I $M reference.cpp $M/build/libmfem.a -o reference
//
// 用法:
//   ./reference                          // 默认 -src ab, 写 ref.mesh / ref.gf
//   ./reference -src a -o sup/a          // 只开 heater_a
//   ./reference -m block_fine.msh -o fine

#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

using namespace std;
using namespace mfem;

// ---- block.geo 定义的属性号 (与 dsl/faces.py 无关, 刻意独立) ----------------
static const int ATTR_MATRIX = 1, ATTR_HEATER_A = 2, ATTR_HEATER_B = 3;
static const int BDR_LEFT = 1, BDR_RIGHT = 2;   // left: x=0   right: x=0.1

// ---- 物理参数 (与 prompt.txt 一一对应) --------------------------------------
static const double K_STEEL = 50.0, K_COPPER = 400.0;
static const double Q_A = 5.0e7, Q_B = 2.0e7;
static const double T_LEFT = 20.0, T_RIGHT = 60.0;

// ---- block.geo 的几何 (仅用于自检, 不参与求解) ------------------------------
static const double VOL_A = 0.03 * 0.03 * 0.03;          // heater_a
static const double VOL_B = 0.03 * 0.04 * 0.04;          // heater_b
static const double VOL_MATRIX = 0.1 * 0.1 * 0.1 - VOL_A - VOL_B;
static const double FACE_AREA = 0.1 * 0.1;

// 属性 -> 体积, 由网格实测
static void MeasureVolumes(Mesh &mesh, double vol[4])
{
   for (int a = 0; a <= 3; a++) { vol[a] = 0.0; }
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      const int a = mesh.GetElement(i)->GetAttribute();
      if (a >= 1 && a <= 3) { vol[a] += mesh.GetElementVolume(i); }
   }
}

// 一个边界属性上的面积 = ∮ 1 dS, 用 BoundaryLFIntegrator 直接积出来
static double BoundaryArea(FiniteElementSpace &fes, int bdr_attr)
{
   Array<int> mk(fes.GetMesh()->bdr_attributes.Max());
   mk = 0;
   mk[bdr_attr - 1] = 1;
   ConstantCoefficient one(1.0);
   LinearForm s(&fes);
   s.AddBoundaryIntegrator(new BoundaryLFIntegrator(one), mk);
   s.Assemble();
   return s.Sum();
}

static bool Check(const char *what, double got, double want, double rtol)
{
   const double rel = fabs(got - want) / fabs(want);
   printf("  %-26s %18.12e  期望 %18.12e  相对 %8.2e  %s\n",
          what, got, want, rel, rel <= rtol ? "ok" : "✗ 不符");
   return rel <= rtol;
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "block.msh";
   const char *out = "ref";
   const char *src = "ab";
   int order = 2;
   double rel_tol = 1e-12;
   int max_iter = 20000;

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "输入网格 (gmsh msh22)");
   args.AddOption(&out, "-o", "--out", "输出前缀, 写 <前缀>.mesh 和 <前缀>.gf");
   args.AddOption(&src, "-src", "--source", "启用哪些热源: ab | a | b | none (叠加校验用)");
   args.AddOption(&order, "-o2", "--order", "H1 阶次");
   args.AddOption(&rel_tol, "-t", "--tol", "CG 相对容差 (CGSolver 语义: 直接是范数比)");
   args.AddOption(&max_iter, "-i", "--max-iter", "CG 最大迭代");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   const string s(src);
   if (s != "ab" && s != "a" && s != "b" && s != "none")
   {
      cerr << "-src 只能是 ab | a | b | none, 收到 " << s << endl;
      return 1;
   }
   const double q_a = (s == "ab" || s == "a") ? Q_A : 0.0;
   const double q_b = (s == "ab" || s == "b") ? Q_B : 0.0;

   Mesh mesh(mesh_file);
   const int dim = mesh.Dimension();
   cout << "网格     : " << mesh_file << "  单元=" << mesh.GetNE()
        << "  顶点=" << mesh.GetNV()
        << "  体属性最大号=" << mesh.attributes.Max()
        << "  面属性最大号=" << mesh.bdr_attributes.Max() << endl;
   cout << "热源     : -src " << s << "  (q_a=" << q_a << ", q_b=" << q_b << ")" << endl;

   if (mesh.attributes.Max() != 3 || mesh.bdr_attributes.Max() != 6)
   {
      cerr << "属性数不对: 期望 3 个体属性 / 6 个面属性 —— block.geo 的物理组没建全" << endl;
      return 1;
   }

   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);
   cout << "自由度   : " << fespace.GetTrueVSize() << "  (H1 阶次 " << order << ")" << endl;

   // ---------- ① 几何自检: 物理组绑错的话这里立刻炸 ----------
   cout << "\n[① 属性体积 / 面积自检]" << endl;
   double vol[4];
   MeasureVolumes(mesh, vol);
   bool geom_ok = true;
   geom_ok &= Check("matrix   体积 (attr 1)", vol[ATTR_MATRIX], VOL_MATRIX, 1e-10);
   geom_ok &= Check("heater_a 体积 (attr 2)", vol[ATTR_HEATER_A], VOL_A, 1e-10);
   geom_ok &= Check("heater_b 体积 (attr 3)", vol[ATTR_HEATER_B], VOL_B, 1e-10);
   for (int b = 1; b <= 6; b++)
   {
      char label[32];
      snprintf(label, sizeof(label), "面积 (bdr attr %d)", b);
      geom_ok &= Check(label, BoundaryArea(fespace, b), FACE_AREA, 1e-10);
   }
   if (!geom_ok)
   {
      cerr << "\n✗ 几何自检未通过 —— block.geo 的物理组绑错了, 不要用这个网格" << endl;
      return 2;
   }

   // ---------- 分区物性 (属性 -> 值), 与 render.py 用同一个 MFEM 设施但代码独立 ----------
   Vector k_vec(3), f_vec(3);
   k_vec(ATTR_MATRIX - 1) = K_STEEL;
   k_vec(ATTR_HEATER_A - 1) = K_COPPER;
   k_vec(ATTR_HEATER_B - 1) = K_COPPER;
   f_vec(ATTR_MATRIX - 1) = 0.0;
   f_vec(ATTR_HEATER_A - 1) = q_a;
   f_vec(ATTR_HEATER_B - 1) = q_b;
   PWConstCoefficient k_coef(k_vec), f_coef(f_vec);

   const double total_power = q_a * VOL_A + q_b * VOL_B;

   // ---------- 本质边界: 只有 left / right; 其余四面绝热是自然边界, 什么都不用做 ----------
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[BDR_LEFT - 1] = 1;
   ess_bdr[BDR_RIGHT - 1] = 1;
   Array<int> ess_tdof_list;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

   GridFunction T(&fespace);
   T = 0.0;
   {
      Array<int> mk(mesh.bdr_attributes.Max());
      mk = 0; mk[BDR_LEFT - 1] = 1;
      ConstantCoefficient v(T_LEFT);
      T.ProjectBdrCoefficient(v, mk);
   }
   {
      Array<int> mk(mesh.bdr_attributes.Max());
      mk = 0; mk[BDR_RIGHT - 1] = 1;
      ConstantCoefficient v(T_RIGHT);
      T.ProjectBdrCoefficient(v, mk);
   }

   LinearForm b(&fespace);
   b.AddDomainIntegrator(new DomainLFIntegrator(f_coef));
   b.Assemble();

   BilinearForm a(&fespace);
   a.AddDomainIntegrator(new DiffusionIntegrator(k_coef));
   a.Assemble();

   // 残差校验要用**未消元**的 A 和 b, 而 FormLinearSystem 会就地消元, 所以先留一份副本。
   Vector b_full(b);
   BilinearForm a_res(&fespace);
   a_res.AddDomainIntegrator(new DiffusionIntegrator(k_coef));
   a_res.Assemble();
   a_res.Finalize();

   SparseMatrix A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, T, b, A, X, B);

   // CGSolver::SetRelTol 的语义是**范数比**(solvers.cpp 里 r0 = nom*rel_tol*rel_tol, 而
   // nom 本身已是平方量) —— 与 PCG() 自由函数不同, 后者内部还要再开一次根号。
   GSSmoother M(A);
   CGSolver cg;
   cg.SetOperator(A);
   cg.SetPreconditioner(M);
   cg.SetRelTol(rel_tol);
   cg.SetMaxIter(max_iter);
   cg.SetPrintLevel(0);
   cg.Mult(B, X);
   a.RecoverFEMSolution(X, b, T);

   cout << "\n求解     : " << (cg.GetConverged() ? "收敛" : "**未收敛**")
        << "  迭代=" << cg.GetNumIterations()
        << "  最终残差=" << cg.GetFinalNorm() << endl;
   if (!cg.GetConverged())
   {
      cerr << "✗ CG 未收敛 —— 参考解不可用" << endl;
      return 3;
   }

   // ---------- ② 离散热平衡: Σ(本质边界自由度上的残差) 应精确等于 −总功率 ----------
   // A·1 = 0 (常函数梯度为零) ⟹ 1ᵀ(A·T − b) = −∫f; 而内部自由度上残差为零, 故全部集中在
   // 本质边界。这是离散恒等式, 不是通量恢复的近似。
   cout << "\n[② 离散热平衡]" << endl;
   Vector R(fespace.GetTrueVSize());
   a_res.SpMat().Mult(T, R);
   R -= b_full;

   double flux_left = 0.0, flux_right = 0.0;
   {
      Array<int> mk(mesh.bdr_attributes.Max()), dofs;
      mk = 0; mk[BDR_LEFT - 1] = 1;
      fespace.GetEssentialTrueDofs(mk, dofs);
      for (int i = 0; i < dofs.Size(); i++) { flux_left += R(dofs[i]); }
      mk = 0; mk[BDR_RIGHT - 1] = 1;
      fespace.GetEssentialTrueDofs(mk, dofs);
      for (int i = 0; i < dofs.Size(); i++) { flux_right += R(dofs[i]); }
   }
   printf("  总产热                     %18.12e W\n", total_power);
   printf("  经 left  (x=0)   流出       %18.12e W\n", -flux_left);
   printf("  经 right (x=0.1) 流出       %18.12e W\n", -flux_right);
   const double balance = -(flux_left + flux_right);
   printf("  两面合计                   %18.12e W\n", balance);
   if (total_power > 0.0)
   {
      const double rel = fabs(balance - total_power) / total_power;
      printf("  相对失衡                   %18.2e   %s\n", rel, rel < 1e-9 ? "ok" : "✗ 不符");
      if (rel >= 1e-9)
      {
         cerr << "\n✗ 热平衡不成立 —— 源项或边界条件有问题" << endl;
         return 4;
      }
   }
   else
   {
      printf("  (无源, 两面合计应为 0)     %18.2e W\n", balance);
   }

   // ---------- ④ 物理直觉抽查 ----------
   cout << "\n[④ 物理抽查]" << endl;
   printf("  T 范围                     [%.6f, %.6f] ℃\n", T.Min(), T.Max());
   printf("  非有限值个数               %d\n", T.CheckFinite());

   // ---------- 落盘 ----------
   const string prefix(out);
   // 注意: 不要在内存里 UniformRefinement 后再存盘 —— order≥2 时 .mesh/.gf 往返会因边自由度
   // 重编号而错位(内存里报 1e-11, 读回来差 2 K)。要加密请改 block.geo 的 lc。
   mesh.Save((prefix + ".mesh").c_str(), 17);
   {
      ofstream gf((prefix + ".gf").c_str());
      gf.precision(17);
      T.Save(gf);
   }
   cout << "\n写出     : " << prefix << ".mesh  /  " << prefix << ".gf" << endl;
   return 0;
}
