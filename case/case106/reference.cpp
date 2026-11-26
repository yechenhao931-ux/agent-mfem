// Translation-equivariant reference; reuses the independent case9 solver.
// Run with no options in this directory after meshing holes.geo.
// -world-check file.msh validates a candidate in WORLD coordinates.
// No visualization options: only ref.mesh is translated, not parent VTK files.
#define main case9_reference_main
#include "../case9/reference.cpp"
#undef main
#include <string>

static void to_world(const Vector &x, Vector &y)
{ y=x; y(0)+=.1; y(1)-=.05; y(2)+=.02; }
static void to_local(const Vector &x, Vector &y)
{ y=x; y(0)-=.1; y(1)+=.05; y(2)-=.02; }

int main(int argc, char **argv)
{
   if (argc==3 && std::string(argv[1])=="-translate-parent")
   {
      // The parent GF is copied verbatim. Preserve saved high-order DOF ordering.
      Mesh mesh(argv[2], 0, 0, false);
      if (!check_geometry(mesh)) { return 2; }
      mesh.Transform(to_world);
      mesh.Save("ref.mesh",17);
      return 0;
   }
   if (argc==3 && std::string(argv[1])=="-world-check")
   {
      Mesh mesh(argv[2]);
      if (mesh.Dimension()!=3 || mesh.SpaceDimension()!=3) { return 2; }
      mesh.Transform(to_local);
      return check_geometry(mesh) ? 0 : 2;
   }
   if (argc!=1) { std::cerr << "Use no options, -world-check mesh, or -translate-parent mesh\n"; return 1; }
   int code=case9_reference_main(argc,argv);
   if (code) { return code; }
   Mesh mesh("ref.mesh", 0, 0, false);
   mesh.Transform(to_world);
   mesh.Save("ref.mesh",17);
   // Scalar FE coefficients and t=200 s metadata are unchanged by translation.
   return 0;
}
