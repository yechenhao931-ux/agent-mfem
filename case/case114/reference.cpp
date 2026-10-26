// Independent, interface-fitted Q2 reference. No Agent renderer or Gmsh input.
// Numerical reference only: verify refinement before installing ref.mesh/ref.gf.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace mfem;
using namespace std;

int main(int argc, char **argv)
{
   int n = 80;
   OptionsParser args(argc, argv);
   args.AddOption(&n, "-n", "--cells", "Cells per axis; positive multiple of 20.");
   args.Parse();
   if (!args.Good() || n < 20 || n % 20)
   { args.PrintUsage(cerr); return 2; }
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, true, .1, .1);
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      ElementTransformation *tr = mesh.GetElementTransformation(e);
      Vector x(2);
      tr->Transform(Geometries.GetCenter(tr->GetGeometryType()), x);
      bool insert = false;
      for (int i = 0; i < 3; ++i)
         for (int j = 0; j < 3; ++j)
         {
            double x0 = .015 + .03*i, y0 = .015 + .03*j;
            insert |= x(0) > x0 && x(0) < x0+.015 && x(1) > y0 && x(1) < y0+.015;
         }
      mesh.GetElement(e)->SetAttribute(insert ? 2 : 1);
   }
   for (int e = 0; e < mesh.GetNBE(); ++e)
   {
      ElementTransformation *tr = mesh.GetBdrElementTransformation(e);
      Vector x(2);
      tr->Transform(Geometries.GetCenter(tr->GetGeometryType()), x);
      mesh.GetBdrElement(e)->SetAttribute(fabs(x(0)) < 1e-12 ? 1 :
                                         fabs(x(0)-.1) < 1e-12 ? 2 : 3);
   }
   mesh.SetAttributes();
   H1_FECollection fec(2, 2);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> left(3), right(3), fixed(3), essential;
   left = 0; right = 0; fixed = 0;
   left[0] = right[1] = fixed[0] = fixed[1] = 1;
   fes.GetEssentialTrueDofs(fixed, essential);
   GridFunction temperature(&fes);
   temperature = 0.;
   ConstantCoefficient hot(100.), cold(20.);
   temperature.ProjectBdrCoefficient(hot, left);
   temperature.ProjectBdrCoefficient(cold, right);
   Vector conductivities(2); conductivities(0) = .02; conductivities(1) = 400.;
   PWConstCoefficient conductivity(conductivities);
   BilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator(conductivity)); a.Assemble();
   LinearForm b(&fes); b = 0.;
   SparseMatrix A;
   Vector X, B;
   a.FormLinearSystem(essential, temperature, b, A, X, B);
   GSSmoother prec(A);
   CGSolver solver;
   solver.SetOperator(A); solver.SetPreconditioner(prec);
   solver.SetRelTol(1e-13); solver.SetAbsTol(0.);
   solver.SetMaxIter(20000); solver.SetPrintLevel(0); solver.Mult(B, X);
   Vector residual(B.Size()); A.Mult(X, residual); residual -= B;
   double relative = residual.Norml2()/B.Norml2();
   a.RecoverFEMSolution(X, b, temperature);
   if (!solver.GetConverged() || !isfinite(relative) || relative > 1e-9 || temperature.CheckFinite())
   { cerr << "Invalid reference: residual=" << relative << endl; return 3; }
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf"); field << setprecision(17); temperature.Save(field); field.close();
   ParaViewDataCollection pv("case114_reference", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(17);
   pv.RegisterField("temperature", &temperature); pv.SetCycle(0); pv.SetTime(0.); pv.Save();
   cout << setprecision(17) << "{\"converged\":true,\"ndofs\":" << fes.GetTrueVSize()
        << ",\"iterations\":" << solver.GetNumIterations()
        << ",\"relative_residual\":" << relative << "}" << endl;
}
