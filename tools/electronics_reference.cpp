// Fixed-physics reference/auditor for cases 108--110. No DSL or renderer calls.
// Geometry is shared with the candidate; exact volume/area and location checks
// provide separate evidence. This is not an independent CAD implementation.
#include "mfem.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace mfem;
#ifndef ELECTRONICS_CASE
#define ELECTRONICS_CASE 108
#endif

static void require(bool ok, const char *message)
{ if (!ok) { throw std::runtime_error(message); } }
static bool near(double a, double b)
{ return std::abs(a-b) <= 1e-12 + 1e-7*std::abs(b); }
static int cpu_region(const Vector &x)
{
   if (x(2)<.001) { return 2; }
   if (x(2)>.004) { return 3; }
   const double pos[4][2]={{.006,.006},{.024,.006},{.006,.024},{.024,.024}};
   for (int j=0;j<4;++j)
   {
      if (x(0)>pos[j][0] && x(0)<pos[j][0]+.01 &&
          x(1)>pos[j][1] && x(1)<pos[j][1]+.01)
      {
         if (x(2)>.0015 && x(2)<.003) { return 4+j; }
         if (x(2)>.003 && x(2)<.004) { return 8+j; }
      }
   }
   return 1;
}

int main(int argc, char **argv)
{
   try
   {
      const int id=ELECTRONICS_CASE;
      const char *mesh_file="mesh.msh", *field_file="";
      int order=2;
      OptionsParser args(argc,argv);
      args.AddOption(&mesh_file,"-m","--mesh","Input mesh.");
      args.AddOption(&field_file,"-g","--field","Audit an existing field instead of solving.");
      args.AddOption(&order,"-o","--order","Reference finite element order.");
      args.Parse();
      if (!args.Good()) { args.PrintUsage(std::cerr); return 1; }
      // A saved high-order GridFunction depends on the saved element ordering.
      // Refinement marking during reload can permute tetrahedra and corrupt it.
      const bool reading_field=std::strlen(field_file)>0;
      Mesh mesh(mesh_file, 0, reading_field ? 0 : 1, !reading_field);
      require(mesh.Dimension()==3,"Expected 3D mesh");
      const int nr=id==108 ? 11 : 1;
      const double power=id==109 ? 20 : 30;
      const double ambient=25;
      Vector conductivity(nr), source(nr), h(6), inward(6);
      conductivity=id==109 ? 160 : 180; source=0.0; inward=0.0;
      h=id==109 ? 80 : 50;
      std::vector<double> expected_volume;
      std::vector<double> expected_area;
      if (id==108)
      {
         expected_volume={3.8e-6,1.6e-6,3.2e-6,1.5e-7,1.5e-7,1.5e-7,1.5e-7,
                          1e-7,1e-7,1e-7,1e-7};
         expected_area={.0016,.00024,.00024,.00024,.00024,.0016};
         conductivity(0)=3; conductivity(1)=8; conductivity(2)=200;
         const double powers[4]={12,8,6,4};
         for (int j=0;j<4;++j)
         { conductivity(3+j)=120; source(3+j)=powers[j]/1.5e-7; conductivity(7+j)=5; }
         h=10; h(0)=25; h(5)=600;
      }
      else if (id==109)
      {
         expected_volume={12.032e-6};
         expected_area={.002,.0004,.00032,.0004,.00032,.002848};
         h(0)=0; inward(0)=10000;
      }
      else
      {
         expected_volume={18.08e-6};
         expected_area={.002,.000452,.00016,.000452,.00016,.00872};
         h(0)=0; inward(0)=15000;
      }
      require(mesh.attributes.Max()==nr && mesh.bdr_attributes.Max()==6,
              "Unexpected material/boundary attributes");
      std::vector<double> volumes(nr,0), areas(6,0);
      for (int e=0;e<mesh.GetNE();++e)
      {
         const int attr=mesh.GetAttribute(e);
         require(attr>=1 && attr<=nr,"Invalid volume attribute");
         const double volume=mesh.GetElementVolume(e);
         require(std::isfinite(volume) && volume>0,"Nonpositive element volume");
         volumes[attr-1]+=volume;
         if (id==108)
         { Vector x(3); mesh.GetElementCenter(e,x); require(cpu_region(x)==attr,"Misplaced CPU region"); }
      }
      for (int e=0;e<mesh.GetNBE();++e)
      {
         const int attr=mesh.GetBdrAttribute(e);
         require(attr>=1 && attr<=6,"Invalid boundary attribute");
         ElementTransformation *tr=mesh.GetBdrElementTransformation(e);
         const IntegrationRule &ir=IntRules.Get(mesh.GetBdrElementBaseGeometry(e),4);
         for (int j=0;j<ir.GetNPoints();++j)
         { const IntegrationPoint &ip=ir.IntPoint(j); tr->SetIntPoint(&ip); areas[attr-1]+=ip.weight*tr->Weight(); }
         Vector x(3); tr->Transform(Geometries.GetCenter(mesh.GetBdrElementBaseGeometry(e)),x);
         const double lx=id==108?.04:.05, ly=.04, lz=id==108?.006:id==109?.008:.018;
         const int expected=std::abs(x(0))<1e-9 ? 5 : std::abs(x(0)-lx)<1e-9 ? 3 :
                            std::abs(x(1))<1e-9 ? 2 : std::abs(x(1)-ly)<1e-9 ? 4 :
                            std::abs(x(2))<1e-9 ? 1 : 6;
         require(attr==expected,"Boundary tag is on the wrong surface");
         require(id!=108 || attr!=6 || std::abs(x(2)-lz)<1e-9,"CPU top tag misplaced");
      }
      for (int i=0;i<nr;++i) { require(near(volumes[i],expected_volume[i]),"Region volume mismatch"); }
      for (int i=0;i<6;++i) { require(near(areas[i],expected_area[i]),"Boundary area mismatch"); }
      PWConstCoefficient k(conductivity), q(source), hcoef(h), inflow(inward);
      Vector ht(h); ht*=ambient; PWConstCoefficient ambient_load(ht);
      auto audit = [&](GridFunction &temperature, bool converged, int iterations)
      {
         FiniteElementSpace *fes=temperature.FESpace();
         LinearForm heat(fes), loss(fes);
         heat.AddDomainIntegrator(new DomainLFIntegrator(q));
         heat.AddBoundaryIntegrator(new BoundaryLFIntegrator(inflow)); heat.Assemble();
         loss.AddBoundaryIntegrator(new BoundaryLFIntegrator(hcoef)); loss.Assemble();
         double pin=heat.Sum(), pout=loss*temperature-ambient*loss.Sum();
         require(converged && !temperature.CheckFinite(),"Invalid/unconverged temperature");
         require(near(pin,power),"Integrated source power mismatch");
         require(std::abs(pin-pout)/power<1e-6,"Heat balance failed");
         require(temperature.Min()>ambient-1e-4,"Temperature below ambient");
         std::ofstream report("audit.json"); report<<std::setprecision(17);
         report<<"{\"case\":"<<id<<",\"ndofs\":"<<fes->GetTrueVSize()
               <<",\"elements\":"<<mesh.GetNE()<<",\"converged\":true,\"iterations\":"<<iterations
               <<",\"input_W\":"<<pin<<",\"convection_W\":"<<pout
               <<",\"relative_heat_imbalance\":"<<std::abs(pin-pout)/power
               <<",\"T_min_C\":"<<temperature.Min()<<",\"T_max_C\":"<<temperature.Max()
               <<",\"region_volumes_m3\":[";
         for (int i=0;i<nr;++i) { if(i)report<<","; report<<volumes[i]; }
         report<<"],\"boundary_areas_m2\":[";
         for (int i=0;i<6;++i) { if(i)report<<","; report<<areas[i]; }
         report<<"]}\n";
         std::cout<<"case"<<id<<": "<<fes->GetTrueVSize()<<" DOFs; heat "<<pin<<" / "<<pout
                  <<" W; temperature "<<temperature.Min()<<" .. "<<temperature.Max()<<" C\n";
      };
      if (std::strlen(field_file))
      {
         std::ifstream input(field_file); require(bool(input),"Missing field file");
         GridFunction temperature(&mesh,input); audit(temperature,true,-1); return 0;
      }
      H1_FECollection fec(order,3); FiniteElementSpace fes(&mesh,&fec);
      require(fes.GetTrueVSize()<=350000,"Reference exceeds 350000 DOFs");
      BilinearForm a(&fes); a.AddDomainIntegrator(new DiffusionIntegrator(k));
      a.AddBoundaryIntegrator(new BoundaryMassIntegrator(hcoef)); a.Assemble();
      LinearForm b(&fes); b.AddDomainIntegrator(new DomainLFIntegrator(q));
      b.AddBoundaryIntegrator(new BoundaryLFIntegrator(inflow));
      b.AddBoundaryIntegrator(new BoundaryLFIntegrator(ambient_load)); b.Assemble();
      GridFunction temperature(&fes); temperature=ambient;
      Array<int> essential; SparseMatrix A; Vector X,B;
      a.FormLinearSystem(essential,temperature,b,A,X,B);
      GSSmoother prec(A); CGSolver solver; solver.SetOperator(A); solver.SetPreconditioner(prec);
      solver.SetRelTol(1e-12); solver.SetMaxIter(20000); solver.SetPrintLevel(0); solver.Mult(B,X);
      a.RecoverFEMSolution(X,b,temperature);
      audit(temperature,solver.GetConverged(),solver.GetNumIterations());
      mesh.Save("ref.mesh",17); std::ofstream gf("ref.gf"); gf.precision(17); temperature.Save(gf);
      std::ofstream meta("ref.meta"); meta<<"problem=steady_heat\n";
      ParaViewDataCollection pv("reference_series", &mesh);
      pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(12);
      pv.SetLevelsOfDetail(order);
      pv.RegisterField("temperature_C", &temperature);
      pv.SetCycle(0); pv.SetTime(0.0); pv.Save();
      require(pv.Error()==DataCollection::No_Error,"ParaView export failed");
      return 0;
   }
   catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 2; }
}
