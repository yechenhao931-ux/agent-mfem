// case5 independent reference: steady conduction through two material layers.
//
// The exact 1D solution is piecewise linear. The heat flux is
// q=(T_left-T_right)/(L1/k1+L2/k2), and temperature and normal heat flux are
// continuous at x=L1. Because the mesh is aligned with the interface, P1 must
// reproduce the exact solution to solver precision.
//
// Generate and run from this directory:
//   gmsh layers.geo -2 -format msh22 -o layers.msh
//   c++ -std=c++11 -O3 -DNDEBUG -I $MFEM_DIR/build -I $MFEM_DIR \
//       reference.cpp $MFEM_DIR/build/libmfem.a -o reference
//   ./reference

#include "mfem.hpp"

#include <cmath>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static const int ATTR_LEFT_LAYER = 1;
static const int ATTR_RIGHT_LAYER = 2;
static const int BDR_LEFT = 1;
static const int BDR_RIGHT = 2;
static const double L1 = 0.08;
static const double L2 = 0.12;
static const double K1 = 10.0;
static const double K2 = 50.0;
static const double T_LEFT = 100.0;
static const double T_RIGHT = 20.0;

static double heat_flux()
{
   return (T_LEFT - T_RIGHT) / (L1 / K1 + L2 / K2);
}

static double exact_temperature(const Vector &x)
{
   const double q = heat_flux();
   if (x(0) <= L1)
   {
      return T_LEFT - q * x(0) / K1;
   }
   const double interface_temperature = T_LEFT - q * L1 / K1;
   return interface_temperature - q * (x(0) - L1) / K2;
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "layers.msh";
   int order = 1;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "input Gmsh mesh");
   args.AddOption(&order, "-o", "--order", "H1 finite-element order");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   Mesh mesh(mesh_file);
   if (mesh.Dimension() != 2 || mesh.attributes.Max() != 2 ||
       mesh.bdr_attributes.Max() != 4)
   {
      cerr << "invalid case5 mesh attributes" << endl;
      return 2;
   }

   double areas[3] = {0.0, 0.0, 0.0};
   for (int i = 0; i < mesh.GetNE(); ++i)
   {
      const int attr = mesh.GetElement(i)->GetAttribute();
      if (attr >= 1 && attr <= 2) { areas[attr] += mesh.GetElementVolume(i); }
   }
   const bool geometry_ok = fabs(areas[ATTR_LEFT_LAYER] - 0.008) < 1e-11 &&
                            fabs(areas[ATTR_RIGHT_LAYER] - 0.012) < 1e-11;
   if (!geometry_ok)
   {
      cerr << "case5 material areas do not match the specification" << endl;
      return 3;
   }

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);

   Array<int> left(mesh.bdr_attributes.Max());
   Array<int> right(mesh.bdr_attributes.Max());
   Array<int> essential(mesh.bdr_attributes.Max());
   left = 0;
   right = 0;
   essential = 0;
   left[BDR_LEFT - 1] = 1;
   right[BDR_RIGHT - 1] = 1;
   essential[BDR_LEFT - 1] = 1;
   essential[BDR_RIGHT - 1] = 1;

   Array<int> ess_tdof;
   fespace.GetEssentialTrueDofs(essential, ess_tdof);

   GridFunction temperature(&fespace);
   temperature = 0.0;
   ConstantCoefficient left_value(T_LEFT);
   ConstantCoefficient right_value(T_RIGHT);
   temperature.ProjectBdrCoefficient(left_value, left);
   temperature.ProjectBdrCoefficient(right_value, right);

   Vector conductivity_values(2);
   conductivity_values(ATTR_LEFT_LAYER - 1) = K1;
   conductivity_values(ATTR_RIGHT_LAYER - 1) = K2;
   PWConstCoefficient conductivity(conductivity_values);

   BilinearForm stiffness(&fespace);
   stiffness.AddDomainIntegrator(new DiffusionIntegrator(conductivity));
   stiffness.Assemble();

   LinearForm load(&fespace);
   load = 0.0;
   load.Assemble();

   SparseMatrix A;
   Vector B, X;
   stiffness.FormLinearSystem(ess_tdof, temperature, load, A, X, B);

   GSSmoother preconditioner(A);
   CGSolver solver;
   solver.SetOperator(A);
   solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-13);
   solver.SetMaxIter(10000);
   solver.SetPrintLevel(0);
   solver.Mult(B, X);
   stiffness.RecoverFEMSolution(X, load, temperature);

   FunctionCoefficient exact(exact_temperature);
   const double l2_error = temperature.ComputeL2Error(exact);
   const double max_error = temperature.ComputeMaxError(exact);
   Vector interface_point(2);
   interface_point(0) = L1;
   interface_point(1) = 0.05;

   cout.precision(12);
   cout << "converged: " << (solver.GetConverged() ? "yes" : "no") << '\n';
   cout << "heat flux: " << heat_flux() << " W/m^2\n";
   cout << "interface temperature: " << exact_temperature(interface_point) << " C\n";
   cout << "temperature range: [" << temperature.Min() << ", "
        << temperature.Max() << "] C\n";
   cout << "L2 error: " << l2_error << '\n';
   cout << "max error: " << max_error << endl;

   if (!solver.GetConverged() || temperature.CheckFinite() != 0 || !(max_error < 1e-8))
   {
      cerr << "case5 self-check failed" << endl;
      return 4;
   }

   // Export the representable analytical field after checking the independent PDE solve.
   temperature.ProjectCoefficient(exact);
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf");
   field.precision(17);
   temperature.Save(field);

   cout << "case5 self-check passed" << endl;
   return 0;
}
