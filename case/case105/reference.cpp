// Independent fitted Cartesian P2 reference, no DSL/renderer dependency.
// Each inclusion has TOTAL power 2 W; only its own volume receives that power.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
using namespace mfem;

static const double xs[]={0,.01,.02,.03,.05,.06};
static const double ys[]={0,.01,.02,.04};
static const double zs[]={0,.004,.006,.01};
static double stretch(double s, const double *cuts, int count)
{
   int i=std::min(static_cast<int>(s),count-1);
   return cuts[i]+(s-i)*(cuts[i+1]-cuts[i]);
}
static void fitted(const Vector &x, Vector &y)
{ y.SetSize(3); y(0)=stretch(x(0),xs,5); y(1)=stretch(x(1),ys,3); y(2)=stretch(x(2),zs,3); }

int main(int argc,char **argv)
{
   int n=4;
   OptionsParser args(argc,argv);
   args.AddOption(&n,"-n","--subdivisions","Cells in each fitted segment");
   args.Parse();
   if (!args.Good() || n<1 || n>12) { return 1; }
   Mesh mesh=Mesh::MakeCartesian3D(5*n,3*n,3*n,Element::HEXAHEDRON,5,3,3);
   mesh.Transform(fitted);
   double volumes[3]={0,0,0};
   for (int e=0;e<mesh.GetNE();++e)
   {
      Vector x(3); mesh.GetElementCenter(e,x);
      const bool yz=x(1)>.01 && x(1)<.02 && x(2)>.004 && x(2)<.006;
      int attr=yz && x(0)>.01 && x(0)<.02 ? 2 :
               (yz && x(0)>.03 && x(0)<.05 ? 3 : 1);
      mesh.GetElement(e)->SetAttribute(attr);
      volumes[attr-1]+=mesh.GetElementVolume(e);
   }
   mesh.SetAttributes();
   if (std::abs(volumes[1]-2e-7)>1e-14 || std::abs(volumes[2]-4e-7)>1e-14
       || std::abs(volumes[0]-2.34e-5)>1e-13) { return 2; }
   H1_FECollection fec(2,3); FiniteElementSpace fes(&mesh,&fec);
   Vector kv(3),qv(3); kv(0)=10; kv(1)=kv(2)=100;
   qv(0)=0; qv(1)=2.0/2e-7; qv(2)=2.0/4e-7;
   PWConstCoefficient k(kv),q(qv); ConstantCoefficient h(100),ambient(2000);
   BilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator(k));
   a.AddBoundaryIntegrator(new BoundaryMassIntegrator(h)); a.Assemble();
   LinearForm b(&fes),heating(&fes),loss_weights(&fes);
   b.AddDomainIntegrator(new DomainLFIntegrator(q));
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(ambient)); b.Assemble();
   heating.AddDomainIntegrator(new DomainLFIntegrator(q)); heating.Assemble();
   loss_weights.AddBoundaryIntegrator(new BoundaryLFIntegrator(h)); loss_weights.Assemble();
   GridFunction temperature(&fes); temperature=20;
   Array<int> essential; SparseMatrix A; Vector X,B;
   a.FormLinearSystem(essential,temperature,b,A,X,B);
   GSSmoother prec(A); CGSolver solver;
   solver.SetOperator(A); solver.SetPreconditioner(prec); solver.SetRelTol(1e-12);
   solver.SetMaxIter(10000); solver.SetPrintLevel(0); solver.Mult(B,X);
   a.RecoverFEMSolution(X,b,temperature);
   double power=heating.Sum(), loss=loss_weights*temperature-20*loss_weights.Sum();
   std::cout.precision(17);
   std::cout << "source power: " << power << " W; convection loss: " << loss << " W\n";
   if (!solver.GetConverged() || temperature.CheckFinite() || std::abs(power-4)>1e-9
       || std::abs(loss-4)>1e-6) { return 3; }
   mesh.Save("ref.mesh",17);
   std::ofstream gf("ref.gf"); gf.precision(17); temperature.Save(gf);
   std::ofstream meta("ref.meta"); meta << "problem=steady_heat\n";
   return 0;
}
