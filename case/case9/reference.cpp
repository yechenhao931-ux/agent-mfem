// Independent case9 reference: three through holes, transient heat, P2 + BE.
// No Agent-MFEM renderer is used. Geometry is checked before any field is saved.
// -check 1: check a candidate mesh only; -dt supports temporal convergence tests.
#include "mfem.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static const double SIZE[3] = {0.2, 0.1, 0.02};
static const double LOW[3][3] = {{0.04,0.02,0}, {0.09,0.055,0}, {0.14,0.025,0}};
static const double HIGH[3][3] = {{0.06,0.05,0.02}, {0.11,0.085,0.02}, {0.16,0.055,0.02}};
static const double VOLUME = 0.000364;
static const double K = 50, RHO = 7850, CP = 460, T0 = 20, HOT = 100, COLD = 20;

static bool in_opening(double x, double y, int h)
{
   const double tol = 1e-9;
   return x > LOW[h][0] + tol && x < HIGH[h][0] - tol &&
          y > LOW[h][1] + tol && y < HIGH[h][1] - tol;
}

static bool check_geometry(Mesh &mesh)
{
   if (mesh.Dimension() != 3 || mesh.SpaceDimension() != 3 || mesh.GetNE() == 0 ||
       mesh.attributes.Size() != 1 || mesh.attributes.Max() != 1 ||
       mesh.bdr_attributes.Size() != 9 || mesh.bdr_attributes.Max() != 9)
   { cerr << "case9 requires one solid and nine boundary attributes\n"; return false; }
   bool ok = true;
   const double tol = 1e-9;
   double volume = 0, area[10] = {};
   for (int i = 0; i < mesh.GetNV(); ++i)
   {
      const double *p = mesh.GetVertex(i);
      for (int a = 0; a < 3; ++a) { ok &= p[a] >= -tol && p[a] <= SIZE[a] + tol; }
   }
   for (int i = 0; i < mesh.GetNE(); ++i)
   {
      ok &= mesh.GetElementBaseGeometry(i) == Geometry::TETRAHEDRON;
      volume += mesh.GetElementVolume(i);
      Vector center(3);
      mesh.GetElementCenter(i, center);
      for (int h = 0; h < 3; ++h) { ok &= !in_opening(center(0), center(1), h); }
   }
   const int axis[7] = {0,2,1,0,1,0,2};
   const double position[7] = {0,0,0,0.2,0.1,0,0.02};
   for (int i = 0; i < mesh.GetNBE(); ++i)
   {
      int attr = mesh.GetBdrElement(i)->GetAttribute();
      if (attr < 1 || attr > 9) { return false; }
      Array<int> vertices;
      mesh.GetBdrElementVertices(i, vertices);
      if (attr <= 6)
      {
         for (int j = 0; j < vertices.Size(); ++j)
         { ok &= fabs(mesh.GetVertex(vertices[j])[axis[attr]] - position[attr]) < tol; }
         if (attr == 1 || attr == 6)
         {
            double x = 0, y = 0;
            for (int j = 0; j < vertices.Size(); ++j)
            { x += mesh.GetVertex(vertices[j])[0]; y += mesh.GetVertex(vertices[j])[1]; }
            for (int h = 0; h < 3; ++h)
            { ok &= !in_opening(x / vertices.Size(), y / vertices.Size(), h); }
         }
      }
      else
      {
         int h = attr - 7;
         bool sidewall = false;
         for (int a = 0; a < 2; ++a)
         {
            for (int side = 0; side < 2; ++side)
            {
               bool on_plane = true;
               double pos = side ? HIGH[h][a] : LOW[h][a];
               for (int j = 0; j < vertices.Size(); ++j)
               { on_plane &= fabs(mesh.GetVertex(vertices[j])[a] - pos) < tol; }
               sidewall |= on_plane;
            }
         }
         ok &= sidewall; // No horizontal caps, even if assigned to a hole tag.
         for (int j = 0; j < vertices.Size(); ++j)
         {
            const double *p = mesh.GetVertex(vertices[j]);
            for (int a = 0; a < 3; ++a)
            { ok &= p[a] >= LOW[h][a] - tol && p[a] <= HIGH[h][a] + tol; }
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
   const double expected[10] = {0,0.0182,0.004,0.002,0.004,0.002,0.0182,0.002,0.002,0.002};
   ok &= fabs(volume - VOLUME) < 1e-12;
   for (int a = 1; a <= 9; ++a) { ok &= fabs(area[a] - expected[a]) < 1e-11; }
   cout << "solid volume: " << volume << " m^3\n"
        << "hole sidewall areas: " << area[7] << ", " << area[8] << ", " << area[9] << " m^2\n"
        << "bottom/top solid area: " << area[1] << "/" << area[6] << " m^2\n"
        << (ok ? "case9 geometry check passed" : "case9 geometry check FAILED") << endl;
   return ok;
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "holes.msh";
   int order = 2, check_only = 0, visualize = 0;
   double dt = 0.5, t_final = 200;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Input mesh.");
   args.AddOption(&order, "-o", "--order", "Reference H1 order (default 2).");
   args.AddOption(&dt, "-dt", "--time-step", "Backward Euler dt in seconds (default 0.5).");
   args.AddOption(&t_final, "-te", "--t-end", "Final time in seconds (default 200).");
   args.AddOption(&check_only, "-check", "--check-mesh-only", "1: geometry check, no field output.");
   args.AddOption(&visualize, "-vis", "--visualize", "1: save ParaView series every 10 seconds.");
   args.Parse();
   if (!args.Good() || order < 1 || !isfinite(dt) || dt <= 0 ||
       !isfinite(t_final) || t_final <= 0 || t_final / dt > 1000000)
   { args.PrintUsage(cerr); return 1; }
   int steps = static_cast<int>(t_final / dt + 0.5);
   if (steps < 1 || fabs(steps * dt - t_final) > 1e-9)
   { cerr << "t_end must be an integer multiple of dt\n"; return 1; }
   cout.precision(12);
   Mesh mesh(mesh_file);
   if (!check_geometry(mesh)) { return 2; }
   if (check_only) { return 0; }

   H1_FECollection fec(order, 3);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> left(9), right(9), essential(9), ess_dofs, hot_dofs, cold_dofs;
   left = 0; right = 0; essential = 0;
   left[4] = 1; right[2] = 1; essential[4] = essential[2] = 1;
   fes.GetEssentialTrueDofs(essential, ess_dofs);
   fes.GetEssentialTrueDofs(left, hot_dofs);
   fes.GetEssentialTrueDofs(right, cold_dofs);
   ConstantCoefficient k(K), rhoc(RHO * CP), hot(HOT), cold(COLD);
   GridFunction lifting(&fes);
   lifting = 0;
   lifting.ProjectBdrCoefficient(hot, left);
   lifting.ProjectBdrCoefficient(cold, right);

   BilinearForm mass(&fes), stiffness(&fes), backward_euler(&fes);
   mass.AddDomainIntegrator(new MassIntegrator(rhoc));
   mass.Assemble(); mass.Finalize();
   stiffness.AddDomainIntegrator(new DiffusionIntegrator(k));
   stiffness.Assemble(); stiffness.Finalize();
   ProductCoefficient dt_k(dt, k);
   backward_euler.AddDomainIntegrator(new MassIntegrator(rhoc));
   backward_euler.AddDomainIntegrator(new DiffusionIntegrator(dt_k));
   backward_euler.Assemble();
   SparseMatrix A;
   backward_euler.FormSystemMatrix(ess_dofs, A);
   GSSmoother preconditioner(A);
   CGSolver solver;
   solver.SetOperator(A); solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-12); solver.SetMaxIter(5000); solver.SetPrintLevel(0);

   // Time-independent Dirichlet lifting: T = w + lifting, w=0 on essential DOFs.
   Vector force(fes.GetVSize()), rhs(fes.GetVSize());
   stiffness.SpMat().Mult(lifting, force); force *= -1;
   GridFunction w(&fes), temperature(&fes);
   w = T0; w -= lifting;
   for (int i = 0; i < ess_dofs.Size(); ++i) { w(ess_dofs[i]) = 0; }
   temperature = w; temperature += lifting;
   // Switching on the hot wall creates an incompatible t=0 boundary condition.
   // Account for the discrete initial lifting explicitly, not as time-integrated heat.
   Vector initial(temperature), old(temperature), delta(fes.GetVSize());
   Vector storage(fes.GetVSize()), reaction(fes.GetVSize()), diffusion(fes.GetVSize());
   delta = temperature; delta -= T0;
   mass.SpMat().Mult(delta, storage);
   double initial_lifting_energy = storage.Sum();
   double net_energy = 0, stored_change = 0, worst_balance = 0, final_rate = 0;
   double hot_power = 0, cold_power = 0;
   ofstream history("history.csv");
   history.precision(17);
   history << "time_s,mean_temperature_C,stored_change_J,net_boundary_energy_J,hot_power_W,cold_power_W\n";
   history << 0 << ',' << T0 + initial_lifting_energy/(RHO*CP*VOLUME) << ",0,0,0,0\n";
   ParaViewDataCollection pv("reference_series", &mesh);
   pv.SetDataFormat(VTKFormat::BINARY);
   pv.SetLevelsOfDetail(order);
   pv.RegisterField("temperature", &temperature);
   if (visualize) { pv.SetCycle(0); pv.SetTime(0); pv.Save(); }
   int save_every = max(1, static_cast<int>(10 / dt + 0.5));

   for (int n = 1; n <= steps; ++n)
   {
      old = temperature;
      mass.SpMat().Mult(w, rhs);
      rhs.Add(dt, force);
      for (int i = 0; i < ess_dofs.Size(); ++i) { rhs(ess_dofs[i]) = 0; }
      solver.Mult(rhs, w);
      if (!solver.GetConverged()) { cerr << "CG failed at step " << n << endl; return 3; }
      temperature = w; temperature += lifting;
      if (temperature.CheckFinite()) { return 3; }

      // Reactions of the uneliminated semidiscrete equation are boundary heat input.
      delta = temperature; delta -= old;
      final_rate = delta.Normlinf() / dt;
      mass.SpMat().Mult(delta, storage);
      reaction = storage; reaction /= dt;
      stiffness.SpMat().Mult(temperature, diffusion); reaction += diffusion;
      hot_power = cold_power = 0;
      for (int i = 0; i < hot_dofs.Size(); ++i) { hot_power += reaction(hot_dofs[i]); }
      for (int i = 0; i < cold_dofs.Size(); ++i) { cold_power += reaction(cold_dofs[i]); }
      net_energy += dt * (hot_power + cold_power);
      delta = temperature; delta -= initial;
      mass.SpMat().Mult(delta, storage);
      stored_change = storage.Sum();
      double balance = fabs(stored_change - net_energy) / max(fabs(stored_change), 1.0);
      worst_balance = max(worst_balance, balance);
      double mean = T0 + (stored_change + initial_lifting_energy)/(RHO*CP*VOLUME);
      history << n*dt << ',' << mean << ',' << stored_change << ',' << net_energy
              << ',' << hot_power << ',' << cold_power << '\n';
      if (visualize && (n % save_every == 0 || n == steps))
      { pv.SetCycle(n); pv.SetTime(n*dt); pv.Save(); }
   }
   bool ok = temperature.Min() >= T0 - 1e-4 && temperature.Max() <= HOT + 1e-4 &&
             stored_change > 0 && net_energy > 0 && worst_balance < 1e-7 && final_rate > 1e-6;
   cout << "elements: " << mesh.GetNE() << ", ndofs: " << fes.GetVSize() << '\n'
        << "dt: " << dt << " s, steps: " << steps << ", t_end: " << steps*dt << " s\n"
        << "initial discrete lifting energy: " << initial_lifting_energy << " J\n"
        << "stored energy change: " << stored_change << " J\n"
        << "integrated net boundary heat: " << net_energy << " J\n"
        << "worst relative energy imbalance: " << worst_balance << '\n'
        << "final maximum nodal heating rate: " << final_rate << " K/s\n"
        << "temperature range: [" << temperature.Min() << ", " << temperature.Max() << "] C\n"
        << (ok ? "case9 self-check passed" : "case9 self-check FAILED") << endl;
   if (!ok) { return 3; }
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf"); field.precision(17); temperature.Save(field);
   ofstream metadata("ref.meta"); metadata.precision(17);
   metadata << "problem=transient_heat\nt_end=" << steps*dt << "\ndt=" << dt << '\n';
   return 0;
}
