// Independent P2 reference for the perforated cold plate. Coordinates are metres.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace mfem;

int main(int argc, char **argv)
{
   const char *path = "reference.msh";
   const char *export_mesh = "";
   OptionsParser args(argc, argv);
   args.AddOption(&path, "-m", "--mesh", "Input Gmsh or MFEM mesh.");
   args.AddOption(&export_mesh, "-export", "--export-mesh", "Convert mesh only, without solving.");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(std::cerr); return 1; }
   Mesh mesh(path);
   if (*export_mesh) { mesh.Save(export_mesh, 17); return 0; }

   // Assign the boundary conditions from the physical face coordinates.
   double top_area = 0;
   for (int i = 0; i < mesh.GetNBE(); ++i)
   {
      Array<int> vertices;
      mesh.GetBdrElementVertices(i, vertices);
      bool hot = true, cold = true, top = true;
      for (int vertex : vertices)
      {
         const double *x = mesh.GetVertex(vertex);
         hot &= std::abs(x[0] - .090) < 1e-9;
         cold &= std::abs(x[0] + .030) < 1e-9;
         top &= std::abs(x[2] - .018) < 1e-9;
      }
      mesh.GetBdrElement(i)->SetAttribute(hot ? 1 : cold ? 2 : top ? 3 : 4);
      if (top)
      {
         ElementTransformation *tr = mesh.GetBdrElementTransformation(i);
         tr->SetIntPoint(&Geometries.GetCenter(Geometry::TRIANGLE));
         top_area += .5 * tr->Weight();
      }
   }
   mesh.SetAttributes();
   if (mesh.bdr_attributes.Size() != 4 || std::abs(top_area - .009408) > 1e-10) { return 2; }
   H1_FECollection fec(2, 3);
   FiniteElementSpace space(&mesh, &fec);
   Array<int> hot(4), cold(4), top(4), ends(4), fixed, hot_dofs, cold_dofs;
   hot = 0; cold = 0; top = 0; ends = 0;
   hot[0] = cold[1] = top[2] = ends[0] = ends[1] = 1;
   space.GetEssentialTrueDofs(ends, fixed);
   space.GetEssentialTrueDofs(hot, hot_dofs);
   space.GetEssentialTrueDofs(cold, cold_dofs);
   ConstantCoefficient k(40), h(160), ambient_load(160*30), hot_T(90), cold_T(10);
   GridFunction temperature(&space);
   temperature = 0.;
   temperature.ProjectBdrCoefficient(hot_T, hot);
   temperature.ProjectBdrCoefficient(cold_T, cold);
   BilinearForm a(&space);
   a.AddDomainIntegrator(new DiffusionIntegrator(k));
   a.AddBoundaryIntegrator(new BoundaryMassIntegrator(h), top);
   a.Assemble(); a.Finalize();
   LinearForm b(&space);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(ambient_load), top);
   b.Assemble();
   const Vector physical_load(b);
   SparseMatrix physical(a.SpMat()), A;
   Vector X, B;
   a.FormLinearSystem(fixed, temperature, b, A, X, B);
   GSSmoother gs(A);
   CGSolver cg;
   cg.SetOperator(A); cg.SetPreconditioner(gs); cg.SetRelTol(1e-13);
   cg.SetMaxIter(10000); cg.SetPrintLevel(0); cg.Mult(B, X);
   a.RecoverFEMSolution(X, b, temperature);
   if (!cg.GetConverged() || temperature.CheckFinite()) { return 3; }
   Vector reaction(temperature.Size());
   physical.Mult(temperature, reaction);
   reaction -= physical_load;
   double hot_W = 0., cold_W = 0.;
   for (int i : hot_dofs) { hot_W += reaction[i]; }
   for (int i : cold_dofs) { cold_W += reaction[i]; }
   LinearForm surface(&space);
   surface.AddBoundaryIntegrator(new BoundaryLFIntegrator(h), top);
   surface.Assemble();
   const double conv_W = surface(temperature) - 160*30*top_area;
   if (!(hot_W > 0 && cold_W < 0 && conv_W > 0) ||
       std::abs(hot_W + cold_W - conv_W) > 1e-8 * hot_W)
   {
      std::cerr << "Reference heat balance failed: " << hot_W << " + " << cold_W
                << " versus " << conv_W << " W of top convection\n";
      return 4;
   }
   mesh.Save("ref.mesh", 17);
   std::ofstream field("ref.gf"), meta("ref.meta");
   field << std::setprecision(17); temperature.Save(field);
   meta << "problem=steady_heat\n";
   field.close(); meta.close();
   if (!field || !meta) { return 5; }
   std::cout << std::setprecision(14) << "{\"ndofs\":" << space.GetTrueVSize()
             << ",\"hot_W\":" << hot_W << ",\"cold_W\":" << cold_W
             << ",\"top_convection_W\":" << conv_W << "}\n";
}
