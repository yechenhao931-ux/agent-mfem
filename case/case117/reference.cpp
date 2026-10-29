// Export independent heat-kernel temperatures to an MFEM Q2 field.
// NOT a PDE solver. scripts/verify_case117.py computes the reference values.
// Input: nx ny nz, vertex coordinates of each axis, then Q2 tensor values
// with z index varying fastest. Each element's quadratic node is its midpoint.
#include "mfem.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
using namespace mfem;
int main(int argc, char **argv)
{
   if (argc != 2) { std::cerr << "usage: reference nodal_values.txt\n"; return 2; }
   std::ifstream input(argv[1]);
   int nx=0, ny=0, nz=0;
   input >> nx >> ny >> nz;
   if (!input || nx<1 || ny<1 || nz<1 || nx>100 || ny>100 || nz>100) { return 2; }
   const int sx=2*nx+1, sy=2*ny+1, sz=2*nz+1;
   const long long count=1LL*sx*sy*sz;
   if (count>2000000) { return 2; }
   std::vector<std::vector<double>> axes(3), nodes(3);
   const int sizes[3]={nx,ny,nz};
   const double lengths[3]={.01,.04,.04};
   for (int a=0; a<3; ++a)
   {
      axes[a].resize(sizes[a]+1);
      for (int i=0; i<=sizes[a]; ++i)
         if (!(input >> axes[a][i]) || !std::isfinite(axes[a][i]) ||
             (i>0 && axes[a][i]<=axes[a][i-1])) { return 3; }
      if (std::abs(axes[a].front())>1e-12 || std::abs(axes[a].back()-lengths[a])>1e-12) { return 3; }
      for (int i=0; i<sizes[a]; ++i)
      { nodes[a].push_back(axes[a][i]); nodes[a].push_back((axes[a][i]+axes[a][i+1])/2); }
      nodes[a].push_back(axes[a].back());
   }
   std::vector<double> values(count);
   for (double &v : values)
      if (!(input >> v) || !std::isfinite(v)) { return 3; }
   std::string extra;
   if (input >> extra) { return 3; }
   Mesh mesh = Mesh::MakeCartesian3D(nx, ny, nz, Element::HEXAHEDRON, .01, .04, .04);
   for (int v=0; v<mesh.GetNV(); ++v)
   {
      double *x=mesh.GetVertex(v);
      for (int a=0; a<3; ++a) { x[a]=axes[a][std::lround(x[a]/lengths[a]*sizes[a])]; }
   }
   H1_FECollection fec(2, 3);
   FiniteElementSpace fes(&mesh, &fec);
   FunctionCoefficient exact([&](const Vector &x) {
      int idx[3];
      for (int a=0; a<3; ++a)
      {
         auto it=std::lower_bound(nodes[a].begin(),nodes[a].end(),x(a)-1e-12);
         MFEM_VERIFY(it!=nodes[a].end() && std::abs(*it-x(a))<1e-10, "not a Q2 node");
         idx[a]=it-nodes[a].begin();
      }
      const int ix=idx[0], iy=idx[1], iz=idx[2];
      MFEM_VERIFY(ix>=0 && ix<sx && iy>=0 && iy<sy && iz>=0 && iz<sz, "node outside tensor grid");
      return values[(ix*sy+iy)*sz+iz];
   });
   GridFunction temperature(&fes);
   temperature.ProjectCoefficient(exact);
   mesh.Save("ref.mesh", 17);
   temperature.Save("ref.gf", 17);
   std::ofstream meta("ref.meta"); meta << "problem=transient_heat\nt_end=10\n";
   ParaViewDataCollection pv("case117_reference", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(17); pv.SetLevelsOfDetail(2);
   pv.RegisterField("temperature", &temperature); pv.SetCycle(1); pv.SetTime(10.); pv.Save();
   std::cout << "reference_dofs=" << fes.GetTrueVSize() << '\n';
}
