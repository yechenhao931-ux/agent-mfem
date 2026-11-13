// Independent artifact inspection. Preserve the serialized mesh/field ordering.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv)
{
   if (argc != 3) { return 2; }
   std::ifstream ms(argv[1]), gs(argv[2]);
   if (!ms || !gs) { return 2; }
   mfem::Mesh mesh(ms, 0, 0, false);
   mfem::GridFunction field(&mesh, gs);
   if (mesh.GetNE() == 0 || field.Size() == 0 ||
       field.FESpace()->GetVDim() != 1) { return 2; }
   for (int i = 0; i < field.Size(); ++i)
   {
      if (!std::isfinite(field[i])) { return 2; }
   }
   int pmin = field.FESpace()->GetElementOrder(0), pmax = pmin;
   double volume = 0;
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      const int p = field.FESpace()->GetElementOrder(e);
      pmin = std::min(pmin, p); pmax = std::max(pmax, p);
      const double v = mesh.GetElementVolume(e);
      if (!std::isfinite(v) || v <= 0) { return 2; }
      volume += v;
   }
   mfem::Vector lo, hi;
   mesh.GetBoundingBox(lo, hi);
   std::cout << std::setprecision(17)
             << "{\"dimension\":" << mesh.Dimension()
             << ",\"elements\":" << mesh.GetNE() << ",\"dofs\":" << field.Size()
             << ",\"order_min\":" << pmin << ",\"order_max\":" << pmax
             << ",\"volume\":" << volume << ",\"origin\":[";
   for (int d = 0; d < mesh.SpaceDimension(); ++d)
   { if (d) { std::cout << ','; } std::cout << lo[d]; }
   std::cout << "],\"size\":[";
   for (int d = 0; d < mesh.SpaceDimension(); ++d)
   { if (d) { std::cout << ','; } std::cout << hi[d]-lo[d]; }
   std::cout << "]}\n";
}
