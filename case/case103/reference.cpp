// Independent analytic reference, not a rendered PDE solve.
// F=-k*T', F'=Q. Left Q=1e5; right Q=0. F(L)=h*(T(L)-20).
// The resulting continuous piecewise quadratic T is exactly representable
// by P2 on the material-fitted mesh. The Agent never receives this formula.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
using namespace mfem;

static double exact_temperature(const Vector &x)
{
   const double a=0.08, b=0.12, k1=10, k2=50, q=1e5, h=25;
   const double f0=(h*(100-20-q*a*a/(2*k1)-q*a*b/k2)-q*a)
                   /(1+h*(a/k1+b/k2));
   if (x(0)<=a) { return 100-(f0*x(0)+q*x(0)*x(0)/2)/k1; }
   const double ti=100-(f0*a+q*a*a/2)/k1;
   return ti-(f0+q*a)*(x(0)-a)/k2;
}

int main(int argc, char **argv)
{
   const char *mesh_file="layers.msh";
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Material-fitted reference mesh");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(std::cerr); return 1; }
   Mesh mesh(mesh_file);
   if (mesh.Dimension()!=2 || mesh.attributes.Max()!=2) { return 2; }
   double area[2]={0,0};
   for (int e=0; e<mesh.GetNE(); ++e)
   {
      const int attr=mesh.GetAttribute(e);
      if (attr<1 || attr>2) { return 2; }
      area[attr-1]+=mesh.GetElementVolume(e);
   }
   if (std::abs(area[0]-.008)>1e-11 || std::abs(area[1]-.012)>1e-11) { return 2; }
   H1_FECollection fec(2,2);
   FiniteElementSpace fes(&mesh,&fec);
   GridFunction temperature(&fes);
   FunctionCoefficient exact(exact_temperature);
   temperature.ProjectCoefficient(exact);
   const double error=temperature.ComputeMaxError(exact);
   std::cout << "analytic interpolation max error: " << error << " K\n";
   if (temperature.CheckFinite()!=0 || !std::isfinite(error) || error>1e-8) { return 3; }
   mesh.Save("ref.mesh",17);
   std::ofstream gf("ref.gf"); gf.precision(17); temperature.Save(gf);
   std::ofstream meta("ref.meta"); meta << "problem=steady_heat\n";
   return 0;
}
