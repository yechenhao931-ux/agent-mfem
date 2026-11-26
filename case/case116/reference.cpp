// Analytical ideal-step slab cooling, dimensional adaptation of COMSOL's
// Heat Conduction in a Finite Slab. This projects a series, not a PDE solve.
// Run in an output directory: writes ref.mesh/ref.gf/ref.meta at t=60 s,
// and an ASCII ParaView collection at 1,4,10,20,40,60 s.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace mfem;

double time_s = 60.;
double exact_temperature(const Vector &x)
{
   const double pi = std::acos(-1.), length = .02, alpha = 1e-6;
   double theta = 0.;
   for (int n = 1; n < 256; n += 2)
   {
      const double wave = n*pi/length;
      theta += 4./(n*pi)*std::sin(wave*x(0))*std::exp(-alpha*wave*wave*time_s);
   }
   return 20. + 80.*theta;
}

int main()
{
   Mesh mesh = Mesh::MakeCartesian2D(800, 2, Element::QUADRILATERAL, true, .02, .002);
   H1_FECollection fec(4, 2);
   FiniteElementSpace fes(&mesh, &fec);
   GridFunction temperature(&fes);
   FunctionCoefficient exact(exact_temperature);
   ParaViewDataCollection pv("case116_reference", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII);
   pv.SetPrecision(17);
   pv.SetLevelsOfDetail(4);
   pv.RegisterField("temperature", &temperature);
   int cycle = 0;
   for (double t : {1., 4., 10., 20., 40., 60.})
   {
      time_s = t;
      temperature.ProjectCoefficient(exact);
      pv.SetCycle(++cycle);
      pv.SetTime(t);
      pv.Save();
   }
   mesh.Save("ref.mesh", 17);
   temperature.Save("ref.gf", 17);
   std::ofstream meta("ref.meta");
   meta << "problem=transient_heat\nt_end=60\n";
   std::cout << std::setprecision(17) << "reference_dofs=" << fes.GetTrueVSize()
             << " t_end=" << time_s << '\n';
   return 0;
}
