// case4 independent reference: steady 2D conduction with Robin convection.
//
// -k T'' = 0, T(0)=100, -k T'(L)=h(T(L)-T_inf).
// The exact solution is linear, with
// q = h(T_left-T_inf)/(1+hL/k) and T(x)=T_left-qx/k.
// A conforming P1 solution must reproduce it to solver precision.
//
// Generate and run from this directory:
//   gmsh convection.geo -2 -format msh22 -o convection.msh
//   c++ -std=c++11 -O3 -DNDEBUG -I $MFEM_DIR/build -I $MFEM_DIR \
//       reference.cpp $MFEM_DIR/build/libmfem.a -o reference
//   ./reference

#include "mfem.hpp"

#include <cmath>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static const int BDR_LEFT = 1;
static const int BDR_RIGHT = 2;
static const double LENGTH = 0.2;
static const double K_COND = 10.0;
static const double H_CONV = 25.0;
static const double T_LEFT = 100.0;
static const double T_INF = 20.0;

static double exact_temperature(const Vector &x)
{
   const double heat_flux = H_CONV * (T_LEFT - T_INF) /
                            (1.0 + H_CONV * LENGTH / K_COND);
   return T_LEFT - heat_flux * x(0) / K_COND;
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "convection.msh";
   int order = 1;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "input Gmsh mesh");
   args.AddOption(&order, "-o", "--order", "H1 finite-element order");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   Mesh mesh(mesh_file);
   if (mesh.Dimension() != 2 || mesh.bdr_attributes.Max() != 4)
   {
      cerr << "invalid case4 mesh attributes" << endl;
      return 2;
   }

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);

   Array<int> left(mesh.bdr_attributes.Max());
   Array<int> right(mesh.bdr_attributes.Max());
   left = 0;
   right = 0;
   left[BDR_LEFT - 1] = 1;
   right[BDR_RIGHT - 1] = 1;

   Array<int> ess_tdof;
   fespace.GetEssentialTrueDofs(left, ess_tdof);

   GridFunction temperature(&fespace);
   temperature = 0.0;
   ConstantCoefficient left_value(T_LEFT);
   temperature.ProjectBdrCoefficient(left_value, left);

   ConstantCoefficient conductivity(K_COND);
   ConstantCoefficient h(H_CONV);
   ConstantCoefficient h_t_inf(H_CONV * T_INF);

   BilinearForm stiffness(&fespace);
   stiffness.AddDomainIntegrator(new DiffusionIntegrator(conductivity));
   stiffness.AddBoundaryIntegrator(new BoundaryMassIntegrator(h), right);
   stiffness.Assemble();

   LinearForm load(&fespace);
   load.AddBoundaryIntegrator(new BoundaryLFIntegrator(h_t_inf), right);
   load.Assemble();

   SparseMatrix A;
   Vector B, X;
   stiffness.FormLinearSystem(ess_tdof, temperature, load, A, X, B);

   GSSmoother preconditioner(A);
   CGSolver solver;
   solver.SetOperator(A);
   solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-13);
   solver.SetMaxIter(5000);
   solver.SetPrintLevel(0);
   solver.Mult(B, X);
   stiffness.RecoverFEMSolution(X, load, temperature);

   FunctionCoefficient exact(exact_temperature);
   const double l2_error = temperature.ComputeL2Error(exact);
   const double max_error = temperature.ComputeMaxError(exact);
   const double exact_right = exact_temperature(Vector({LENGTH, 0.0}));

   cout.precision(12);
   cout << "converged: " << (solver.GetConverged() ? "yes" : "no") << '\n';
   cout << "temperature range: [" << temperature.Min() << ", "
        << temperature.Max() << "] C\n";
   cout << "exact right temperature: " << exact_right << " C\n";
   cout << "L2 error: " << l2_error << '\n';
   cout << "max error: " << max_error << endl;

   if (!solver.GetConverged() || temperature.CheckFinite() != 0 || !(max_error < 1e-8))
   {
      cerr << "case4 self-check failed" << endl;
      return 3;
   }

   // Export the representable analytical field after checking the independent PDE solve.
   temperature.ProjectCoefficient(exact);
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf");
   field.precision(17);
   temperature.Save(field);

   cout << "case4 self-check passed" << endl;
   return 0;
}
