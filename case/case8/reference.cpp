// Independent steady-heat reference for case8. Default: P2 on a 5 mm tet mesh.
// Checks the z-through hole before solving. -check 1 validates a candidate mesh
// without solving or writing fields. Use the same check on the DSL output before
// comparing temperatures: a filled-in cavity must never be silently skipped.
#include "mfem.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static const double LENGTH[3] = {0.2, 0.1, 0.02};
static const double HOLE_MIN[3] = {0.08, 0.03, 0.0};
static const double HOLE_MAX[3] = {0.12, 0.07, 0.02};
static const double K = 50.0;
static const double HOT = 100.0, COLD = 20.0;

static bool check_geometry(Mesh &mesh)
{
   if (mesh.Dimension() != 3 || mesh.SpaceDimension() != 3 || mesh.GetNE() == 0 ||
       mesh.attributes.Size() != 1 || mesh.attributes.Max() != 1 ||
       mesh.bdr_attributes.Size() != 7 || mesh.bdr_attributes.Max() != 7)
   {
      cerr << "case8 requires one solid and exactly seven boundary attributes\n";
      return false;
   }
   bool ok = true;
   double volume = 0.0, area[8] = {};
   const double tol = 1e-9;
   for (int i = 0; i < mesh.GetNV(); ++i)
   {
      const double *p = mesh.GetVertex(i);
      for (int a = 0; a < 3; ++a) { ok &= p[a] >= -tol && p[a] <= LENGTH[a] + tol; }
   }
   for (int i = 0; i < mesh.GetNE(); ++i)
   {
      volume += mesh.GetElementVolume(i);
      Vector center(3);
      mesh.GetElementCenter(i, center);
      bool inside_hole = true;
      for (int a = 0; a < 3; ++a)
      { inside_hole &= center(a) > HOLE_MIN[a] + tol && center(a) < HOLE_MAX[a] - tol; }
      ok &= !inside_hole;
   }
   // Attribute -> exterior coordinate plane; cavity 7 is checked separately.
   const int axis[7] = {0, 2, 1, 0, 1, 0, 2};
   const double position[7] = {0, 0, 0, 0.2, 0.1, 0, 0.02};
   for (int i = 0; i < mesh.GetNBE(); ++i)
   {
      const int attr = mesh.GetBdrElement(i)->GetAttribute();
      Array<int> vertices;
      mesh.GetBdrElementVertices(i, vertices);
      if (attr < 7)
      {
         for (int j = 0; j < vertices.Size(); ++j)
         { ok &= fabs(mesh.GetVertex(vertices[j])[axis[attr]] - position[attr]) < tol; }
         if (attr == 1 || attr == 6)
         {
            // Openings must not be covered by top/bottom boundary triangles.
            double x = 0, y = 0;
            for (int j = 0; j < vertices.Size(); ++j)
            { x += mesh.GetVertex(vertices[j])[0]; y += mesh.GetVertex(vertices[j])[1]; }
            x /= vertices.Size(); y /= vertices.Size();
            ok &= !(x > HOLE_MIN[0] + tol && x < HOLE_MAX[0] - tol &&
                    y > HOLE_MIN[1] + tol && y < HOLE_MAX[1] - tol);
         }
      }
      else
      {
         bool on_one_hole_face = false;
         for (int a = 0; a < 2; ++a) // Four x/y sidewalls only, never z-normal caps.
         {
            for (int side = 0; side < 2; ++side)
            {
               bool on_plane = true;
               const double pos = side ? HOLE_MAX[a] : HOLE_MIN[a];
               for (int j = 0; j < vertices.Size(); ++j)
               { on_plane &= fabs(mesh.GetVertex(vertices[j])[a] - pos) < tol; }
               on_one_hole_face |= on_plane;
            }
         }
         ok &= on_one_hole_face;
         for (int j = 0; j < vertices.Size(); ++j)
         {
            const double *p = mesh.GetVertex(vertices[j]);
            for (int a = 0; a < 3; ++a)
            { ok &= p[a] >= HOLE_MIN[a] - tol && p[a] <= HOLE_MAX[a] + tol; }
         }
      }
      ElementTransformation *tr = mesh.GetBdrElementTransformation(i);
      const IntegrationRule &ir = IntRules.Get(mesh.GetBdrElementGeometry(i), 2);
      for (int j = 0; j < ir.GetNPoints(); ++j)
      {
         const IntegrationPoint &ip = ir.IntPoint(j);
         tr->SetIntPoint(&ip);
         area[attr] += ip.weight * tr->Weight();
      }
   }
   const double expected_area[8] = {0, 0.0184, 0.004, 0.002, 0.004, 0.002, 0.0184, 0.0032};
   ok &= fabs(volume - 0.000368) < 1e-12;
   for (int i = 1; i <= 7; ++i) { ok &= fabs(area[i] - expected_area[i]) < 1e-11; }
   cout << "solid volume: " << volume << " m^3\n"
        << "through-hole sidewall area: " << area[7] << " m^2\n"
        << "bottom/top solid area: " << area[1] << "/" << area[6] << " m^2\n"
        << (ok ? "case8 geometry check passed" : "case8 geometry check FAILED") << endl;
   return ok;
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "cavity.msh";
   int order = 2, check_only = 0;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Input mesh.");
   args.AddOption(&order, "-o", "--order", "H1 finite-element order (reference default: 2).");
   args.AddOption(&check_only, "-check", "--check-mesh-only", "1: geometry validation only, no field output.");
   args.Parse();
   if (!args.Good() || order < 1) { args.PrintUsage(cerr); return 1; }
   cout.precision(12);
   Mesh mesh(mesh_file);
   if (!check_geometry(mesh)) { return 2; }
   if (check_only) { return 0; }

   H1_FECollection fec(order, 3);
   FiniteElementSpace fespace(&mesh, &fec);
   Array<int> left(7), right(7), essential(7);
   left = 0; right = 0; essential = 0;
   left[4] = 1; right[2] = 1;
   essential[4] = essential[2] = 1;
   Array<int> essential_dofs, hot_dofs, cold_dofs;
   fespace.GetEssentialTrueDofs(essential, essential_dofs);
   fespace.GetEssentialTrueDofs(left, hot_dofs);
   fespace.GetEssentialTrueDofs(right, cold_dofs);

   GridFunction temperature(&fespace);
   temperature = 0.0;
   ConstantCoefficient hot(HOT), cold(COLD), conductivity(K);
   temperature.ProjectBdrCoefficient(hot, left);
   temperature.ProjectBdrCoefficient(cold, right);
   LinearForm load(&fespace);
   load = 0.0;
   load.Assemble();
   BilinearForm stiffness(&fespace);
   stiffness.AddDomainIntegrator(new DiffusionIntegrator(conductivity));
   stiffness.Assemble();
   stiffness.Finalize();
   // Keep the uneliminated operator for independent reaction/energy accounting.
   SparseMatrix physical_stiffness(stiffness.SpMat());
   SparseMatrix A;
   Vector X, B;
   stiffness.FormLinearSystem(essential_dofs, temperature, load, A, X, B);
   GSSmoother preconditioner(A);
   CGSolver solver;
   solver.SetOperator(A);
   solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-13);
   solver.SetMaxIter(10000);
   solver.SetPrintLevel(0);
   solver.Mult(B, X);
   stiffness.RecoverFEMSolution(X, load, temperature);

   Vector reactions(temperature.Size());
   physical_stiffness.Mult(temperature, reactions);
   double hot_power = 0.0, cold_power = 0.0;
   for (int i = 0; i < hot_dofs.Size(); ++i) { hot_power += reactions(hot_dofs[i]); }
   for (int i = 0; i < cold_dofs.Size(); ++i) { cold_power += reactions(cold_dofs[i]); }
   const double balance = fabs(hot_power + cold_power) / max(fabs(hot_power), 1.0);
   const double energy = temperature * reactions;
   const double energy_error = fabs(energy - (HOT - COLD) * hot_power) / max(fabs(energy), 1.0);
   cout << "elements: " << mesh.GetNE() << ", ndofs: " << fespace.GetVSize() << '\n'
        << "converged: " << (solver.GetConverged() ? "yes" : "no") << '\n'
        << "hot input power: " << hot_power << " W\n"
        << "cold reaction: " << cold_power << " W\n"
        << "relative power imbalance: " << balance << '\n'
        << "relative energy identity error: " << energy_error << '\n'
        << "temperature range: [" << temperature.Min() << ", " << temperature.Max() << "] C\n";
   const bool ok = solver.GetConverged() && temperature.CheckFinite() == 0 &&
                   temperature.Min() >= COLD - 1e-5 && temperature.Max() <= HOT + 1e-5 &&
                   hot_power > 0 && hot_power < 40 && balance < 1e-8 && energy_error < 1e-8;
   cout << (ok ? "case8 self-check passed" : "case8 self-check FAILED") << endl;
   if (!ok) { return 3; }
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf");
   field.precision(17);
   temperature.Save(field);
   ofstream metadata("ref.meta");
   metadata << "problem=steady_heat\n";
   return 0;
}
