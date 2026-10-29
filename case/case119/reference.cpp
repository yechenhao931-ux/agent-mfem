// NAFEMS T3, extruded to a 0.1 x 0.01 x 0.01 m solid with insulated sides.
// Independent analytical exporter: complex harmonic response plus decaying
// sine modes cancelling its initial value. No PDE solve or Agent renderer.
// Usage: reference [1|2]; scale 2 checks interpolation refinement at t=32.
#include "mfem.hpp"
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iostream>
using namespace mfem;
const double pi=std::acos(-1.), length=.1, alpha=35./(7200.*440.5), omega=pi/40.;
const std::complex<double> wave=std::sqrt(std::complex<double>(0.,omega/alpha))*length;
double time_s=32.;
double exact_temperature(const Vector &x)
{
   if (x(0)<=0.) { return 0.; }
   if (x(0)>=length) { return 100.*std::sin(omega*time_s); }
   const std::complex<double> harmonic=100.*std::sinh(wave*(x(0)/length))/std::sinh(wave);
   double value=std::imag(harmonic*std::exp(std::complex<double>(0.,omega*time_s)));
   for (int n=1; n<=256; ++n)
   {
      const double np=n*pi, parity=(n%2==1 ? 1. : -1.);
      const double coefficient=std::imag(-200.*np*parity /
         std::complex<double>(np*np,omega*length*length/alpha));
      value+=coefficient*std::exp(-alpha*np*np/(length*length)*time_s)*std::sin(np*x(0)/length);
   }
   return value;
}
int main(int argc,char **argv)
{
   const int scale=argc==1 ? 1 : std::atoi(argv[1]);
   if (argc>2 || (scale!=1 && scale!=2)) { return 2; }
   Mesh mesh=Mesh::MakeCartesian3D(160*scale,1,1,Element::HEXAHEDRON,length,.01,.01);
   H1_FECollection fec(2,3);
   FiniteElementSpace fes(&mesh,&fec);
   GridFunction temperature(&fes);
   FunctionCoefficient exact(exact_temperature);
   ParaViewDataCollection pv("case119_reference",&mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(17); pv.SetLevelsOfDetail(2);
   pv.RegisterField("temperature",&temperature);
   int cycle=0;
   for (double t : {1.,8.,20.,32.})
   {
      if (scale==2 && t!=32.) { continue; }
      time_s=t; temperature.ProjectCoefficient(exact);
      pv.SetCycle(++cycle); pv.SetTime(t); pv.Save();
   }
   mesh.Save("ref.mesh",17); temperature.Save("ref.gf",17);
   std::ofstream meta("ref.meta"); meta << "problem=transient_heat\nt_end=32\n";
   Vector p(3); p(0)=.08; p(1)=p(2)=.005;
   std::cout.precision(17);
   std::cout << "analytic_target_C=" << exact_temperature(p) << '\n';
}
