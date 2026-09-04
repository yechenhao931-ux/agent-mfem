// Independent reference for a rectangular heat-flux slit scanning over a 3D plate.
// The renderer is not used. With every base boundary adiabatic, Backward Euler
// must conserve the absorbed boundary energy as stored thermal energy.

#include "mfem.hpp"

#include <cmath>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static const double K_COND = 1.38;
static const double RHO = 2200.0;
static const double C_HEAT = 740.0;
static const double T_INITIAL = 20.0;
static const double PEAK_FLUX = 10000.0;
static const double SLIT_LENGTH = 0.04;
static const double SLIT_WIDTH = 0.006;
static const double CENTER_X0 = 0.02;
static const double CENTER_Y0 = 0.03;
static const double VELOCITY_X = 0.06;
static const double ACTIVE_START = 0.0;
static const double ACTIVE_END = 0.8;
static const double EDGE_SMOOTHING = 0.0015;

static double smooth_window(double coordinate, double full_width)
{
   const double half = 0.5 * full_width;
   return 0.5 * (tanh((coordinate + half) / EDGE_SMOOTHING) -
                 tanh((coordinate - half) / EDGE_SMOOTHING));
}

static double slit_flux(const Vector &x, double t)
{
   if (t < ACTIVE_START || t > ACTIVE_END) { return 0.0; }
   const double center_x = CENTER_X0 + VELOCITY_X * t;
   const double dx = x(0) - center_x;
   const double dy = x(1) - CENTER_Y0;
   // The slit major axis is y (90 degrees from x), so |dy| limits length and
   // |dx| limits the narrow width.
   return PEAK_FLUX * smooth_window(dy, SLIT_LENGTH) *
          smooth_window(dx, SLIT_WIDTH);
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "slit_plate.msh";
   int order = 1;
   double dt = 0.01;
   double t_final = 1.0;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "input Gmsh mesh");
   args.AddOption(&order, "-o", "--order", "H1 finite-element order");
   args.AddOption(&dt, "-dt", "--time-step", "Backward Euler time step");
   args.AddOption(&t_final, "-te", "--t-end", "final time");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   Mesh mesh(mesh_file);
   if (mesh.Dimension() != 3 || mesh.bdr_attributes.Max() != 6)
   {
      cerr << "invalid case7 mesh attributes" << endl;
      return 2;
   }

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);
   ConstantCoefficient conductivity(K_COND);
   ConstantCoefficient heat_capacity(RHO * C_HEAT);
   FunctionCoefficient absorbed_flux(slit_flux);

   Array<int> top_marker(mesh.bdr_attributes.Max());
   top_marker = 0;
   top_marker[6 - 1] = 1;

   BilinearForm mass(&fespace);
   mass.AddDomainIntegrator(new MassIntegrator(heat_capacity));
   mass.Assemble();
   mass.Finalize();

   BilinearForm stiffness(&fespace);
   stiffness.AddDomainIntegrator(new DiffusionIntegrator(conductivity));
   stiffness.Assemble();
   stiffness.Finalize();

   BilinearForm backward_euler(&fespace);
   backward_euler.AddDomainIntegrator(new MassIntegrator(heat_capacity));
   ProductCoefficient dt_conductivity(dt, conductivity);
   backward_euler.AddDomainIntegrator(new DiffusionIntegrator(dt_conductivity));
   backward_euler.Assemble();

   Array<int> no_essential_dofs;
   SparseMatrix system;
   backward_euler.FormSystemMatrix(no_essential_dofs, system);

   DSmoother preconditioner(system);
   CGSolver solver;
   solver.SetOperator(system);
   solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-12);
   solver.SetMaxIter(5000);
   solver.SetPrintLevel(0);

   GridFunction temperature(&fespace);
   temperature = T_INITIAL;
   LinearForm surface_load(&fespace);
   surface_load.AddBoundaryIntegrator(
       new BoundaryLFIntegrator(absorbed_flux), top_marker);

   const int steps = static_cast<int>(t_final / dt + 0.5);
   Vector mass_temperature(temperature.Size());
   Vector rhs(temperature.Size());
   Vector next(temperature.Size());
   double injected_energy = 0.0;
   bool converged = true;

   for (int step = 1; step <= steps; ++step)
   {
      absorbed_flux.SetTime(step * dt);
      surface_load.Assemble();
      injected_energy += dt * surface_load.Sum();

      mass.SpMat().Mult(temperature, mass_temperature);
      rhs = mass_temperature;
      rhs.Add(dt, surface_load);
      solver.Mult(rhs, next);
      if (!solver.GetConverged()) { converged = false; }
      temperature = next;
   }

   Vector temperature_rise(temperature);
   temperature_rise -= T_INITIAL;
   Vector stored_density(temperature.Size());
   mass.SpMat().Mult(temperature_rise, stored_density);
   const double stored_energy = stored_density.Sum();
   const double nominal_energy = PEAK_FLUX * SLIT_LENGTH * SLIT_WIDTH *
                                 (ACTIVE_END - ACTIVE_START);
   const double balance_error = fabs(stored_energy - injected_energy) / injected_energy;
   const double quadrature_error = fabs(injected_energy - nominal_energy) / nominal_energy;

   cout.precision(12);
   cout << "steps: " << steps << '\n';
   cout << "converged: " << (converged ? "yes" : "no") << '\n';
   cout << "nominal absorbed energy: " << nominal_energy << " J\n";
   cout << "integrated absorbed energy: " << injected_energy << " J\n";
   cout << "stored energy: " << stored_energy << " J\n";
   cout << "relative energy imbalance: " << balance_error << '\n';
   cout << "surface quadrature error: " << quadrature_error << '\n';
   cout << "temperature range: [" << temperature.Min() << ", "
        << temperature.Max() << "] C" << endl;

   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf");
   field.precision(17);
   temperature.Save(field);
   ofstream metadata("ref.meta");
   metadata << "problem=transient_heat\n" << "t_end=" << steps * dt << '\n';

   // A consistent FE mass matrix is not nodally positivity-preserving for a
   // discontinuous moving boundary load, so permit a small bounded undershoot;
   // energy conservation and mesh/time convergence are the primary oracles.
   const bool ok = converged && temperature.CheckFinite() == 0 &&
                   temperature.Min() >= T_INITIAL - 0.5 &&
                   temperature.Max() > T_INITIAL &&
                   balance_error < 1e-8 && quadrature_error < 0.05;
   cout << (ok ? "case7 self-check passed" : "case7 self-check failed") << endl;
   return ok ? 0 : 3;
}
