// Proper rotation (x,y,z)_new=(z,x,y)_old of the independent case7 problem.
// Solve in the original frame, rotate the mesh WITHOUT reordering FE DOFs.
// Attributes are also permuted to the new Cartesian face convention.
#define main case7_reference_main
#include "../case7/reference.cpp"
#undef main
#include <string>

static void rotate_to_side(const Vector &x, Vector &y)
{ y.SetSize(3); y(0)=x(2); y(1)=x(0); y(2)=x(1); }

int main(int argc, char **argv)
{
   int n=60;
   double step=.0025;
   OptionsParser options(argc,argv);
   options.AddOption(&n,"-n","--resolution","Original x cells, multiple of 20");
   options.AddOption(&step,"-dt","--time-step","Reference BE step");
   options.Parse();
   if (!options.Good() || n<20 || n%20 || !std::isfinite(step) || step<=0
       || std::abs(std::round(1/step)*step-1)>1e-10
       || std::abs(std::round(.8/step)*step-.8)>1e-10) { return 1; }
   Mesh mesh=Mesh::MakeCartesian3D(n,3*n/5,n/20,Element::HEXAHEDRON,.1,.06,.002);
   mesh.Save("reference_local.mesh",17);
   std::string dt_string=std::to_string(step);
   char program[]="reference", m[]="-m", path[]="reference_local.mesh";
   char o[]="-o", order[]="2", dt[]="-dt";
   char *args[]={program,m,path,o,order,dt,&dt_string[0]};
   int code=case7_reference_main(7,args);
   if (code) { return code; }
   Mesh solved("ref.mesh", 0, 0, false); solved.Transform(rotate_to_side);
   const int mapping[7]={0,5,1,4,6,2,3};
   for (int e=0; e<solved.GetNBE(); ++e)
   { solved.GetBdrElement(e)->SetAttribute(mapping[solved.GetBdrAttribute(e)]); }
   solved.SetAttributes();
   solved.Save("ref.mesh",17);
   return 0;
}
