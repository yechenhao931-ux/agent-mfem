// Independent case101 solver: top slit scanning over three z-through holes.
// Reuses case9's geometry contract, not the Agent-MFEM renderer or DSL.
// P2 + backward Euler; only actual solid top triangles absorb the incoming flux.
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
static const double K = 50, RHO = 7850, CP = 460, T0 = 20;
static const double Q0 = 100000, LENGTH = 0.08, WIDTH = 0.015, EPS = 0.005;
static const double X0 = 0.02, Y0 = 0.05, VX = 0.02, OFF = 8;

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
   { cerr << "case101 requires one solid and nine boundary attributes\n"; return false; }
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
         ok &= sidewall; // No top/bottom caps tagged as hole walls.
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
   cout << "solid volume: " << volume << " m^3, top solid area: " << area[6] << " m^2\n"
        << (ok ? "case101 geometry check passed" : "case101 geometry check FAILED") << endl;
   return ok;
}

static double window(double s, double width)
{
   return 0.5 * (tanh((s + width/2)/EPS) - tanh((s - width/2)/EPS));
}

static double incoming_flux(const Vector &x, double t)
{
   if (t < 0 || t > OFF) { return 0; }
   // Long direction y, narrow direction x. Positive RHS means heat INTO solid.
   return Q0 * window(x(0) - X0 - VX*t, WIDTH) * window(x(1) - Y0, LENGTH);
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "holes.msh";
   int order = 2, check_only = 0, visualize = 0;
   double dt = 0.025, t_final = 10;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Input Gmsh mesh.");
   args.AddOption(&order, "-o", "--order", "H1 order (default 2).");
   args.AddOption(&dt, "-dt", "--time-step", "Backward Euler dt (default 0.025 s).");
   args.AddOption(&t_final, "-te", "--t-end", "Final time (default 10 s).");
   args.AddOption(&check_only, "-check", "--check-mesh-only", "1: check geometry only.");
   args.AddOption(&visualize, "-vis", "--visualize", "1: save ParaView series every 0.5 s.");
   args.Parse();
   if (!args.Good() || order < 1 || !isfinite(dt) || dt <= 0 ||
       !isfinite(t_final) || t_final <= 0 || t_final/dt > 1000000)
   { args.PrintUsage(cerr); return 1; }
   int steps = static_cast<int>(t_final/dt + 0.5);
   if (steps < 1 || fabs(steps*dt - t_final) > 1e-9 ||
       (t_final >= OFF && fabs(round(OFF/dt)*dt - OFF) > 1e-9))
   { cerr << "t_end and source switch-off must align with dt\n"; return 1; }
   cout.precision(12);
   Mesh mesh(mesh_file);
   if (!check_geometry(mesh)) { return 2; }
   if (check_only) { return 0; }

   H1_FECollection fec(order, 3);
   FiniteElementSpace fes(&mesh, &fec);
   ConstantCoefficient rhoc(RHO*CP), dt_k(dt*K);
   BilinearForm mass(&fes), backward_euler(&fes);
   mass.AddDomainIntegrator(new MassIntegrator(rhoc));
   mass.Assemble(); mass.Finalize();
   backward_euler.AddDomainIntegrator(new MassIntegrator(rhoc));
   backward_euler.AddDomainIntegrator(new DiffusionIntegrator(dt_k));
   backward_euler.Assemble();
   Array<int> no_essential_dofs;
   SparseMatrix A;
   backward_euler.FormSystemMatrix(no_essential_dofs, A);
   GSSmoother preconditioner(A);
   CGSolver solver;
   solver.SetOperator(A); solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-12); solver.SetMaxIter(5000); solver.SetPrintLevel(0);

   Array<int> top(9); top = 0; top[5] = 1;
   FunctionCoefficient flux(incoming_flux);
   LinearForm load(&fes);
   // Higher boundary quadrature independently resolves the smooth narrow load.
   BoundaryLFIntegrator *integrator = new BoundaryLFIntegrator(flux);
   integrator->SetIntRule(&IntRules.Get(Geometry::TRIANGLE, 8));
   load.AddBoundaryIntegrator(integrator, top);
   GridFunction temperature(&fes); temperature = T0;
   Vector rhs(fes.GetVSize()), rise(fes.GetVSize()), storage(fes.GetVSize());
   double injected = 0, stored = 0, worst_balance = 0;
   ofstream history("history.csv"); history.precision(17);
   history << "time_s,power_W,injected_energy_J,stored_energy_J,mean_temperature_C,variance_K2,min_C,max_C\n";
   history << "0,0,0,0,20,0,20,20\n"; // No time interval integrated at t=0.
   ParaViewDataCollection pv("reference_series", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetLevelsOfDetail(order);
   pv.RegisterField("temperature", &temperature);
   if (visualize) { pv.SetCycle(0); pv.SetTime(0); pv.Save(); }
   int save_every = max(1, static_cast<int>(0.5/dt + 0.5));
   for (int n = 1; n <= steps; ++n)
   {
      flux.SetTime(n*dt); load.Assemble();
      double power = load.Sum();
      injected += dt*power;
      mass.SpMat().Mult(temperature, rhs); rhs.Add(dt, load);
      solver.Mult(rhs, temperature);
      if (!solver.GetConverged() || temperature.CheckFinite())
      { cerr << "Nonconverged/nonfinite field at step " << n << endl; return 3; }
      rise = temperature; rise -= T0;
      mass.SpMat().Mult(rise, storage); stored = storage.Sum();
      worst_balance = max(worst_balance, fabs(stored-injected)/max(fabs(injected), 1.0));
      double mean = T0 + stored/(RHO*CP*VOLUME);
      rise = temperature; rise -= mean;
      mass.SpMat().Mult(rise, storage);
      double variance = (rise * storage)/(RHO*CP*VOLUME);
      history << n*dt << ',' << power << ',' << injected << ',' << stored << ',' << mean
              << ',' << variance << ',' << temperature.Min() << ',' << temperature.Max() << '\n';
      if (visualize && (n % save_every == 0 || n == steps))
      { pv.SetCycle(n); pv.SetTime(n*dt); pv.Save(); }
   }
   bool ok = stored > 0 && injected > 0 && worst_balance < 1e-7 && temperature.Max() > T0;
   cout << "elements: " << mesh.GetNE() << ", ndofs: " << fes.GetVSize() << '\n'
        << "dt: " << dt << " s, t_end: " << steps*dt << " s\n"
        << "absorbed energy: " << injected << " J, stored energy: " << stored << " J\n"
        << "worst relative energy imbalance: " << worst_balance << '\n'
        << "temperature range: [" << temperature.Min() << ", " << temperature.Max() << "] C\n"
        << (ok ? "case101 self-check passed" : "case101 self-check FAILED") << endl;
   if (!ok) { return 3; }
   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf"); field.precision(17); temperature.Save(field);
   ofstream metadata("ref.meta"); metadata.precision(17);
   metadata << "problem=transient_heat\nt_end=" << steps*dt << "\ndt=" << dt << '\n';
   return 0;
}
