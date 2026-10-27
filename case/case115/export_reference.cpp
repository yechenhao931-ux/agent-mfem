// Convert independently solved structured Q1 temperatures to MFEM mesh/GF/PVD.
// This is an exporter, NOT a reference PDE solver. See scripts/verify_case115.py.
// Input: nx ny, then (ny+1)*(nx+1) finite Celsius values, x index varying fastest.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
using namespace mfem;
using namespace std;
int main(int argc, char **argv)
{
   if (argc != 2) { cerr << "usage: exporter nodal_values.txt\n"; return 2; }
   ifstream input(argv[1]);
   int nx=0, ny=0;
   input >> nx >> ny;
   if (!input || nx < 1 || ny < 1 || (long long)(nx+1)*(ny+1) > 1000000) { return 2; }
   vector<double> values((nx+1)*(ny+1));
   for (double &value : values)
   { if (!(input >> value) || !isfinite(value)) { cerr << "Invalid nodal data\n"; return 3; } }
   string extra;
   if (input >> extra) { cerr << "Unexpected extra nodal data\n"; return 3; }
   Mesh mesh = Mesh::MakeCartesian2D(nx, ny, Element::QUADRILATERAL, true, .1, .00001);
   H1_FECollection fec(1, 2);
   FiniteElementSpace fes(&mesh, &fec);
   GridFunction temperature(&fes);
   temperature = 0.;
   for (int v=0; v<mesh.GetNV(); ++v)
   {
      const double *x = mesh.GetVertex(v);
      int ix = (int)lround(x[0]*nx/.1), iy = (int)lround(x[1]*ny/.00001);
      Array<int> dofs; fes.GetVertexDofs(v, dofs);
      if (ix < 0 || ix > nx || iy < 0 || iy > ny || dofs.Size()!=1) { return 4; }
      temperature(dofs[0]) = values[iy*(nx+1)+ix];
   }
   mesh.Save("ref.mesh", 17); temperature.Save("ref.gf", 17);
   ParaViewDataCollection pv("case115_reference", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII); pv.SetPrecision(17);
   pv.RegisterField("temperature", &temperature); pv.SetCycle(0); pv.SetTime(0.); pv.Save();
   cout << "{\"exported_dofs\":" << fes.GetTrueVSize() << "}\n";
   return 0;
}
