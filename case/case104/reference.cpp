// Independent analytic t=100 s reference: separation of variables, not BE.
// T=20+80*S(x,Lx,t)*S(y,Ly,t),
// S=sum_{n odd} 4/(n*pi)*sin(n*pi*x/L)*exp(-alpha*(n*pi/L)^2*t).
// The initial boundary jump is interpreted for t>0. At 100 s the omitted
// n>=41 tail is negligible. P4 interpolation is checked below and externally.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
using namespace mfem;

static double cooling_factor(double x, double length)
{
   const double pi=std::acos(-1.0), alpha=50.0/(7850*460), time=100;
   double value=0;
   for (int n=1; n<40; n+=2)
   {
      const double wave=n*pi/length;
      value+=4/(n*pi)*std::sin(wave*x)*std::exp(-alpha*wave*wave*time);
   }
   return value;
}
static double exact_temperature(const Vector &x)
{
   return 20+80*cooling_factor(x(0),.2)*cooling_factor(x(1),.1);
}
int main(int argc, char **argv)
{
   int nx=32;
   OptionsParser args(argc,argv);
   args.AddOption(&nx,"-nx","--nx","Reference x cells, even and >=16");
   args.Parse();
   if (!args.Good() || nx<16 || nx%2) { return 1; }
   Mesh mesh=Mesh::MakeCartesian2D(nx,nx/2,Element::QUADRILATERAL,false,.2,.1);
   H1_FECollection fec(4,2);
   FiniteElementSpace fes(&mesh,&fec);
   GridFunction temperature(&fes);
   FunctionCoefficient exact(exact_temperature);
   temperature.ProjectCoefficient(exact);
   const double error=temperature.ComputeMaxError(exact);
   std::cout << "analytic interpolation max error: " << error << " K\n";
   if (temperature.CheckFinite()!=0 || !std::isfinite(error) || error>1e-4) { return 2; }
   mesh.Save("ref.mesh",17);
   std::ofstream gf("ref.gf"); gf.precision(17); temperature.Save(gf);
   std::ofstream meta("ref.meta"); meta << "problem=transient_heat\nt_end=100\n";
   return 0;
}
