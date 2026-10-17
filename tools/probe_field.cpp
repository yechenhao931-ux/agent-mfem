// Evaluate a solved temperature field at arbitrary physical coordinates.
//
// A finite element solution is a function, not a table of nodal numbers:
//
//     u_h(x) = sum_i  u_i * phi_i(x)
//
// so reading it at a point that is not a node takes three steps — locate the
// element containing x, invert that element's isoparametric map to get the
// reference coordinate x_hat, then sum the shape functions there. MFEM already
// implements all three (Mesh::FindPoints does 1+2, GridFunction::GetValue does
// 3), which is why this is a small C++ helper rather than a Python
// reimplementation of element geometry.
//
// Reads <mesh> and <gf> as written by the renderer's dump_solution option (or
// by any other MFEM program — the formats are MFEM's own). Points come from a
// file or stdin as whitespace-separated coordinates, `dim` numbers per point.
// Emits one JSON object so the caller does not have to parse floats by hand.
//
// Points outside the mesh come back as null rather than as an error: sampling a
// grid that overhangs a non-rectangular domain is a normal thing to do, and the
// caller can decide whether that matters. Note MFEM's own caveat on FindPoints
// — it is not guaranteed to locate a point even when one lies inside an element
// (it tries the nearest element centre, then that element's vertex neighbours).
// Cartesian meshes like the ones this project generates are the easy case.
//
// Build (or let agent_mfem/probe.py do it):
//   c++ -std=c++11 -O3 -DNDEBUG -I $MFEM_DIR/build -I $MFEM_DIR \
//       tools/probe_field.cpp $MFEM_DIR/build/libmfem.a -o tools/probe_field

#include "mfem.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace std;
using namespace mfem;

int main(int argc, char *argv[])
{
   const char *mesh_file = "";
   const char *gf_file = "";
   const char *points_file = "";

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file (MFEM format).");
   args.AddOption(&gf_file, "-g", "--grid-function", "GridFunction file (.gf).");
   args.AddOption(&points_file, "-p", "--points",
                  "Whitespace-separated coordinates, dim per point; default stdin.");
   args.Parse();
   if (!args.Good() || !strlen(mesh_file) || !strlen(gf_file))
   {
      args.PrintUsage(cerr);
      return 1;
   }

   // Preserve the mesh ordering paired with the serialized high-order field.
   // Default refinement marking may permute tetrahedral vertices on reload.
   Mesh mesh(mesh_file, 0, 0, false);
   ifstream gfs(gf_file);
   if (!gfs)
   {
      cerr << "cannot open " << gf_file << endl;
      return 1;
   }
   GridFunction u(&mesh, gfs);
   const int dim = mesh.Dimension();

   vector<double> coords;
   {
      ifstream fin;
      if (strlen(points_file))
      {
         fin.open(points_file);
         if (!fin) { cerr << "cannot open " << points_file << endl; return 1; }
      }
      istream &in = strlen(points_file) ? static_cast<istream &>(fin) : cin;
      double v;
      while (in >> v) { coords.push_back(v); }
   }
   if (coords.size() % dim != 0)
   {
      cerr << coords.size() << " numbers is not a whole number of " << dim
           << "D points" << endl;
      return 1;
   }

   const int npts = (int)(coords.size() / dim);
   DenseMatrix point_mat(dim, npts);   // one point per column
   for (int k = 0; k < npts; k++)
   {
      for (int d = 0; d < dim; d++) { point_mat(d, k) = coords[k * dim + d]; }
   }

   Array<int> elem_ids;
   Array<IntegrationPoint> ips;
   // warn=false: unlocated points are reported as null in the JSON instead, so
   // the output stays machine-readable.
   const int found = mesh.FindPoints(point_mat, elem_ids, ips, false);

   cout << "{\"dim\": " << dim << ", \"npts\": " << npts
        << ", \"found\": " << found << ", \"values\": [";
   cout << setprecision(17);
   for (int k = 0; k < npts; k++)
   {
      if (k) { cout << ", "; }
      if (elem_ids[k] < 0) { cout << "null"; }
      else { cout << u.GetValue(elem_ids[k], ips[k]); }
   }
   cout << "]}" << endl;
   return 0;
}
