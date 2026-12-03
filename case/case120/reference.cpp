// Independent steady conduction solve on the hand-built case120 mesh.
#include "mfem.hpp"
#include "mesh_audit.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace mfem;

// The reference .geo tags the hot/cold faces 5/3. Check those labels against
// physical coordinates before imposing them; the topology-only mode ignores IDs.
static bool reference_end_tags_match(Mesh &mesh)
{
   for (int i = 0; i < mesh.GetNBE(); ++i)
   {
      Array<int> vertices;
      mesh.GetBdrElementVertices(i, vertices);
      bool left = true, right = true;
      for (int vertex : vertices)
      {
         const double x = mesh.GetVertex(vertex)[0];
         left &= std::abs(x) < 1e-9;
         right &= std::abs(x - 0.120) < 1e-9;
      }
      const int tag = mesh.GetBdrAttribute(i);
      if ((tag == 5) != left || (tag == 3) != right) { return false; }
   }
   return true;
}

int main(int argc, char *argv[])
{
   const char *path = "reference.msh";
   int order = 2, check_only = 0;
   OptionsParser args(argc, argv);
   args.AddOption(&path, "-m", "--mesh", "Input MFEM or Gmsh mesh.");
   args.AddOption(&order, "-o", "--order", "Reference H1 polynomial order.");
   args.AddOption(&check_only, "-check", "--check-mesh-only", "1: audit topology and exit.");
   args.Parse();
   if (!args.Good() || order < 1 || (check_only != 0 && check_only != 1))
   { args.PrintUsage(std::cerr); return 1; }
   std::ifstream input(path);
   if (!input) { std::cerr << "Cannot read mesh: " << path << '\n'; return 1; }
   if (check_only) { mfem::out.Disable(); }
   Mesh mesh(input);
   if (!case120::audit_mesh(mesh, std::cout)) { return 2; }
   if (check_only) { return 0; }
   if (!reference_end_tags_match(mesh))
   { std::cerr << "Incorrect hot/cold boundary tags on reference mesh\n"; return 3; }

   H1_FECollection fec(order, 3);
   FiniteElementSpace space(&mesh, &fec);
   Array<int> hot(mesh.bdr_attributes.Max()), cold(hot.Size()), ends(hot.Size());
   hot = 0; cold = 0; ends = 0;
   hot[4] = cold[2] = ends[4] = ends[2] = 1;
   Array<int> fixed_dofs, hot_dofs, cold_dofs;
   space.GetEssentialTrueDofs(ends, fixed_dofs);
   space.GetEssentialTrueDofs(hot, hot_dofs);
   space.GetEssentialTrueDofs(cold, cold_dofs);

   ConstantCoefficient hot_temperature(100.0), cold_temperature(20.0), conductivity(40.0);
   GridFunction temperature(&space);
   temperature = 0.0;
   temperature.ProjectBdrCoefficient(hot_temperature, hot);
   temperature.ProjectBdrCoefficient(cold_temperature, cold);
   LinearForm source(&space);
   source = 0.0;
   source.Assemble();
   BilinearForm diffusion(&space);
   diffusion.AddDomainIntegrator(new DiffusionIntegrator(conductivity));
   diffusion.Assemble();
   diffusion.Finalize();
   SparseMatrix physical_operator(diffusion.SpMat());
   SparseMatrix matrix;
   Vector solution, rhs;
   diffusion.FormLinearSystem(fixed_dofs, temperature, source, matrix, solution, rhs);
   GSSmoother preconditioner(matrix);
   CGSolver solver;
   solver.SetOperator(matrix);
   solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-13);
   solver.SetMaxIter(10000);
   solver.SetPrintLevel(0);
   solver.Mult(rhs, solution);
   diffusion.RecoverFEMSolution(solution, source, temperature);

   Vector reaction(temperature.Size());
   physical_operator.Mult(temperature, reaction);
   double hot_watts = 0.0, cold_watts = 0.0;
   for (int dof : hot_dofs) { hot_watts += reaction[dof]; }
   for (int dof : cold_dofs) { cold_watts += reaction[dof]; }
   std::cout << std::setprecision(15) << "elements=" << mesh.GetNE()
             << " dofs=" << space.GetTrueVSize() << " hot_W=" << hot_watts
             << " cold_W=" << cold_watts << '\n';
   if (!solver.GetConverged() || temperature.CheckFinite() != 0 ||
       temperature.Min() < 20.0 - 1e-5 || temperature.Max() > 100.0 + 1e-5 ||
       !(hot_watts > 0) || !(cold_watts < 0) ||
       std::abs(hot_watts + cold_watts) > 1e-8 * hot_watts)
   { std::cerr << "Reference solution failed convergence, bounds or heat balance\n"; return 4; }

   std::ofstream grid("ref.mesh"), field("ref.gf"), meta("ref.meta");
   grid.precision(17);
   field.precision(17);
   mesh.Print(grid);
   temperature.Save(field);
   meta << "problem=steady_heat\n";
   grid.close(); field.close(); meta.close();
   if (!grid || !field || !meta)
   { std::cerr << "Failed to write reference artifacts\n"; return 5; }
   return 0;
}
