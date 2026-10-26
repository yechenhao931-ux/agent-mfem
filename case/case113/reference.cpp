// Independent MFEM reproduction of NAFEMS T4, not Agent-generated code.
// Specification and target: https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t4.htm
// Outputs ref.mesh/ref.gf and ASCII ParaView data in cwd.
// Numerical reference, not an analytic solution. Verify with doubled nx/ny.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace mfem;
using namespace std;

int main(int argc, char **argv)
{
   int nx = 48, ny = 80, order = 2;
   OptionsParser args(argc, argv);
   args.AddOption(&nx, "-nx", "--nx", "Cells in x.");
   args.AddOption(&ny, "-ny", "--ny", "Cells in y.");
   args.AddOption(&order, "-o", "--order", "H1 polynomial order.");
   args.Parse();
   if (!args.Good() || nx < 1 || ny < 1 || order < 1)
   { args.PrintUsage(cerr); return 2; }
   Mesh mesh = Mesh::MakeCartesian2D(nx, ny, Element::QUADRILATERAL, true, .6, 1.0);
   // Assign by coordinates rather than assuming a boundary attribute convention:
   // bottom=1, right=2, top=3, left=4.
   for (int i = 0; i < mesh.GetNBE(); ++i)
   {
      ElementTransformation *tr = mesh.GetBdrElementTransformation(i);
      Vector x(2);
      tr->Transform(Geometries.GetCenter(tr->GetGeometryType()), x);
      int tag = fabs(x(1)) < 1e-10 ? 1 :
                fabs(x(0)-.6) < 1e-10 ? 2 :
                fabs(x(1)-1.) < 1e-10 ? 3 : 4;
      mesh.GetBdrElement(i)->SetAttribute(tag);
   }
   mesh.SetAttributes();
   H1_FECollection fec(order, 2);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> bottom(4), convection(4), essential;
   bottom = 0; convection = 0;
   bottom[0] = 1; convection[1] = convection[2] = 1;
   fes.GetEssentialTrueDofs(bottom, essential);
   GridFunction temperature(&fes);
   temperature = 0.0;
   ConstantCoefficient hot(100.), k(52.), h(750.), ambient_load(0.);
   temperature.ProjectBdrCoefficient(hot, bottom);
   BilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator(k));
   a.AddBoundaryIntegrator(new BoundaryMassIntegrator(h), convection);
   a.Assemble();
   LinearForm b(&fes);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(ambient_load), convection);
   b.Assemble();
   SparseMatrix A;
   Vector X, B;
   a.FormLinearSystem(essential, temperature, b, A, X, B);
   GSSmoother preconditioner(A);
   CGSolver solver;
   solver.SetOperator(A); solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-12); solver.SetMaxIter(20000); solver.SetPrintLevel(0);
   solver.Mult(B, X);
   if (!solver.GetConverged()) { cerr << "Reference failed to converge\n"; return 3; }
   Vector residual(B.Size());
   A.Mult(X, residual); residual -= B;
   const double relative_residual = residual.Norml2()/B.Norml2();
   a.RecoverFEMSolution(X, b, temperature);
   if (temperature.CheckFinite() || !isfinite(relative_residual) || relative_residual > 1e-9)
   { cerr << "Invalid reference field or residual\n"; return 4; }
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf"); field << setprecision(17); temperature.Save(field);
   field.close();
   ParaViewDataCollection pv("case113_reference", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(17);
   pv.RegisterField("temperature", &temperature);
   pv.SetCycle(0); pv.SetTime(0.); pv.Save();
   cout << setprecision(17) << "{\"converged\":true,\"ndofs\":" << fes.GetTrueVSize()
        << ",\"iterations\":" << solver.GetNumIterations()
        << ",\"relative_residual\":" << relative_residual << "}" << endl;
   return 0;
}
