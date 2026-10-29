// Analytic symmetric Robin series, independently bisected in C++ (Python uses
// Brent roots). Projects the closed-form field; does not solve the heat PDE.
// Run in an output directory: reference [1|2]. Scale 1 exports five times,
// scale 2 exports only t=120 to check reference interpolation refinement.
#include "mfem.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
using namespace mfem;
const int terms=64;
const double pi=std::acos(-1.);
const double half_size[3]={.03,.02,.01};
const double bi[3]={.6,.2,.4};
std::array<std::array<double,terms>,3> roots,weights;
double time_s=120.;
double exact_temperature(const Vector &x)
{
   double theta=1.;
   for (int a=0; a<3; ++a)
   {
      double value=0.;
      for (int n=0; n<terms; ++n)
      {
         const double mu=roots[a][n];
         value+=weights[a][n]*std::cos(mu*(x(a)-half_size[a])/half_size[a])
                *std::exp(-2.5e-6*mu*mu/(half_size[a]*half_size[a])*time_s);
      }
      theta*=value;
   }
   return 20.+80.*theta;
}
int main(int argc,char **argv)
{
   const int scale=argc==1 ? 1 : std::atoi(argv[1]);
   if (argc>2 || (scale!=1 && scale!=2)) { return 2; }
   for (int a=0; a<3; ++a)
      for (int n=0; n<terms; ++n)
      {
         double lo=n*pi+1e-12,hi=(n+.5)*pi-1e-12;
         for (int j=0; j<80; ++j)
         {
            const double mid=(lo+hi)/2;
            if (mid*std::tan(mid)>bi[a]) { hi=mid; } else { lo=mid; }
         }
         const double mu=(lo+hi)/2;
         roots[a][n]=mu;
         weights[a][n]=4*std::sin(mu)/(2*mu+std::sin(2*mu));
      }
   Mesh mesh=Mesh::MakeCartesian3D(24*scale,16*scale,8*scale,Element::HEXAHEDRON,.06,.04,.02);
   H1_FECollection fec(2,3);
   FiniteElementSpace fes(&mesh,&fec);
   GridFunction temperature(&fes);
   FunctionCoefficient exact(exact_temperature);
   ParaViewDataCollection pv("case118_reference",&mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(17); pv.SetLevelsOfDetail(2);
   pv.RegisterField("temperature",&temperature);
   int cycle=0;
   for (double t : {1.,10.,30.,60.,120.})
   {
      if (scale==2 && t!=120.) { continue; }
      time_s=t; temperature.ProjectCoefficient(exact);
      pv.SetCycle(++cycle); pv.SetTime(t); pv.Save();
   }
   mesh.Save("ref.mesh",17); temperature.Save("ref.gf",17);
   std::ofstream meta("ref.meta"); meta << "problem=transient_heat\nt_end=120\n";
   std::cout << "reference_dofs=" << fes.GetTrueVSize() << '\n';
}
