// case6 independent reference: transient conduction driven by a moving Gaussian.
//
// All boundaries are insulated, so Backward Euler has an exact discrete energy
// identity: integral rho*c*(T_final-T0) dV equals the sum over time of
// dt*integral q(x,t_n) dV. The program checks this identity after every source
// position has been assembled. This catches wrong source amplitude, path timing,
// load assembly, and time integration without sharing agent-mfem renderer code.
//
// Generate and run from this directory:
//   gmsh moving_gaussian.geo -2 -format msh22 -o moving_gaussian.msh
//   c++ -std=c++11 -O3 -DNDEBUG -I $MFEM_DIR/build -I $MFEM_DIR \
//       reference.cpp $MFEM_DIR/build/libmfem.a -o reference
//   ./reference

#include "mfem.hpp"

#include <cmath>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static const double K_COND = 50.0;
static const double RHO = 8000.0;
static const double C_HEAT = 400.0;
static const double T_INITIAL = 20.0;
static const double AMPLITUDE = 1.0e8;
static const double SIGMA = 0.008;

static void source_center(double t, double &cx, double &cy)
{
   if (t <= 0.5)
   {
      const double s = t / 0.5;
      cx = 0.02 + 0.06 * s;
      cy = 0.02;
   }
   else
   {
      const double s = (t - 0.5) / 0.5;
      cx = 0.08;
      cy = 0.02 + 0.06 * s;
   }
}

static double moving_source(const Vector &x, double t)
{
   double cx, cy;
   source_center(t, cx, cy);
   const double dx = x(0) - cx;
   const double dy = x(1) - cy;
   return AMPLITUDE * exp(-(dx * dx + dy * dy) / (2.0 * SIGMA * SIGMA));
}

int main(int argc, char *argv[])
{
   const char *mesh_file = "moving_gaussian.msh";
   int order = 2;
   double dt = 0.005;
   double t_final = 1.0;
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "input Gmsh mesh");
   args.AddOption(&order, "-o", "--order", "H1 finite-element order");
   args.AddOption(&dt, "-dt", "--time-step", "Backward Euler time step");
   args.AddOption(&t_final, "-te", "--t-end", "final time");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cerr); return 1; }

   Mesh mesh(mesh_file);
   if (mesh.Dimension() != 2 || mesh.bdr_attributes.Max() != 4)
   {
      cerr << "invalid case6 mesh attributes" << endl;
      return 2;
   }

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);
   ConstantCoefficient conductivity(K_COND);
   ConstantCoefficient heat_capacity(RHO * C_HEAT);
   FunctionCoefficient source(moving_source);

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

   GSSmoother preconditioner(system);
   CGSolver solver;
   solver.SetOperator(system);
   solver.SetPreconditioner(preconditioner);
   solver.SetRelTol(1e-12);
   solver.SetMaxIter(5000);
   solver.SetPrintLevel(0);

   GridFunction temperature(&fespace);
   temperature = T_INITIAL;
   LinearForm source_load(&fespace);
   source_load.AddDomainIntegrator(new DomainLFIntegrator(source));

   const int steps = static_cast<int>(t_final / dt + 0.5);
   Vector mass_temperature(temperature.Size());
   Vector rhs(temperature.Size());
   Vector next(temperature.Size());
   double injected_energy = 0.0;
   bool converged = true;

   for (int step = 1; step <= steps; ++step)
   {
      source.SetTime(step * dt);
      source_load.Assemble();
      injected_energy += dt * source_load.Sum();

      mass.SpMat().Mult(temperature, mass_temperature);
      rhs = mass_temperature;
      rhs.Add(dt, source_load);
      solver.Mult(rhs, next);
      if (!solver.GetConverged()) { converged = false; }
      temperature = next;
   }

   Vector temperature_rise(temperature);
   temperature_rise -= T_INITIAL;
   Vector stored_density(temperature.Size());
   mass.SpMat().Mult(temperature_rise, stored_density);
   const double stored_energy = stored_density.Sum();
   const double relative_balance = fabs(stored_energy - injected_energy) / injected_energy;

   cout.precision(12);
   cout << "steps: " << steps << '\n';
   cout << "converged: " << (converged ? "yes" : "no") << '\n';
   cout << "injected energy: " << injected_energy << " J/m\n";
   cout << "stored energy: " << stored_energy << " J/m\n";
   cout << "relative energy imbalance: " << relative_balance << '\n';
   cout << "temperature range: [" << temperature.Min() << ", "
        << temperature.Max() << "] C" << endl;

   mesh.Save("ref.mesh", 17);
   ofstream field("ref.gf");
   field.precision(17);
   temperature.Save(field);
   ofstream metadata("ref.meta");
   metadata << "problem=transient_heat\n" << "t_end=" << steps * dt << '\n';

   const bool ok = converged && temperature.CheckFinite() == 0 &&
                   temperature.Min() >= T_INITIAL - 1e-7 &&
                   temperature.Max() > T_INITIAL &&
                   relative_balance < 1e-7;
   cout << (ok ? "case6 self-check passed" : "case6 self-check failed") << endl;
   return ok ? 0 : 3;
}
