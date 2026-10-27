// Independent analytic oracle; never supplied to the online reviewer.
// Default: export ref.mesh/ref.gf in cwd, as required by repeat_case.py.
// With MESH GF: audit a saved candidate field.
#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace mfem;
using namespace std;

double exact_temperature(const Vector &x) { return 100.0 - 1000.0*x(0); }

int main(int argc, char **argv)
{
   FunctionCoefficient exact(exact_temperature);
   cout << setprecision(17);
   if (argc == 3)
   {
      Mesh mesh(argv[1], 0, 0, false); // preserve saved GF element ordering
      ifstream in(argv[2]);
      if (!in) { return 2; }
      GridFunction field(&mesh, in);
      const double error = field.ComputeL2Error(exact);
      // Domain volume: 0.1 * 0.04 * 0.01 m^3. RMS temperature error in K.
      const double rms = error / sqrt(0.00004);
      cout << "{\"rms_error_K\":" << rms << ",\"passed\":"
           << (isfinite(rms) && rms <= 1e-4 ? "true" : "false") << "}" << endl;
      return isfinite(rms) && rms <= 1e-4 ? 0 : 1;
   }
   if (argc != 1) { return 2; }
   Mesh mesh = Mesh::MakeCartesian3D(32, 12, 4, Element::HEXAHEDRON, 0.1, 0.04, 0.01);
   H1_FECollection fec(1, 3);
   FiniteElementSpace space(&mesh, &fec);
   GridFunction field(&space);
   field.ProjectCoefficient(exact);
   ofstream mesh_out("ref.mesh"), field_out("ref.gf");
   mesh_out << setprecision(17); field_out << setprecision(17);
   mesh.Print(mesh_out); field.Save(field_out);
   ParaViewDataCollection pv("case112_reference", &mesh);
   pv.SetDataFormat(VTKFormat::ASCII);
   pv.RegisterField("temperature", &field);
   pv.SetCycle(0); pv.SetTime(0.0); pv.Save();
   cout << "{\"midpoint_temperature_C\":50,\"heat_flux_W_m2\":50000,"
        << "\"through_power_W\":20}" << endl;
   return 0;
}
