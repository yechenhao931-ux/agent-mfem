// Final-time reference for the insulated-y plate, evaluated from the 1D heat series.
// reference.cpp remains the independent backward-Euler solver for convergence studies.
#include "mfem.hpp"
#include <cmath>
#include <fstream>

namespace
{
constexpr double length = 0.2, end_time = 300., alpha = 50./(7850.*460.);
double temperature(const mfem::Vector &position)
{
   const double x = position(0), pi = std::acos(-1.);
   double value = 100.*(1.-x/length);
   for (int n = 1; n <= 32; ++n)
   {
      const double wave = n*pi/length;
      // Sine coefficient of T_initial - T_steady with T_left=100, T_right=0.
      const double coefficient = 2.*(-80.-20.*(n % 2 ? -1. : 1.))/(n*pi);
      value += coefficient * std::sin(wave*x) * std::exp(-alpha*wave*wave*end_time);
   }
   return value;
}
}
int main()
{
   auto mesh = mfem::Mesh::MakeCartesian2D(400, 4, mfem::Element::QUADRILATERAL, false, length, .1);
   mfem::H1_FECollection fec(4, 2);
   mfem::FiniteElementSpace space(&mesh, &fec);
   mfem::GridFunction field(&space);
   mfem::FunctionCoefficient exact(temperature);
   field.ProjectCoefficient(exact);
   if (field.CheckFinite() || field.ComputeMaxError(exact) > 1.e-9) { return 1; }
   mesh.Save("ref.mesh", 17);
   field.Save("ref.gf", 17);
   std::ofstream meta("ref.meta");
   meta << "problem=transient_heat\nt_end=300\n";
   return !meta.good();
}
