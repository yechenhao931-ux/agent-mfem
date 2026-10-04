// Feasibility probe, not an end-to-end heat solver benchmark.
// Compare existing legacy sparse assembly with native CPU partial assembly.
#include "mfem.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace mfem;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start)
{
   return std::chrono::duration<double>(Clock::now() - start).count();
}

double batch(Operator &a, const Vector &x, Vector &y, int count)
{
   const auto start = Clock::now();
   for (int i = 0; i < count; ++i) { a.Mult(x, y); }
   return elapsed(start) / count;
}

int main()
{
   Device device("cpu");
   std::cout << "n,p,ndofs,operator,legacy_setup_ms,pa_setup_ms,"
                "legacy_mult_ms,pa_mult_ms,speedup,relative_error,"
                "legacy_min_ms,legacy_max_ms,pa_min_ms,pa_max_ms,repetitions\n";
   std::cout << std::setprecision(10);
   // p=2 and p=4 have the same number of global unknowns.
   const int cases[][2] = {{16, 1}, {16, 2}, {8, 4}};
   for (const auto &c : cases)
   {
      Mesh mesh = Mesh::MakeCartesian3D(c[0], c[0], c[0], Element::HEXAHEDRON);
      H1_FECollection fec(c[1], 3);
      FiniteElementSpace fes(&mesh, &fec);
      ConstantCoefficient one(1.0), dt(0.001);
      for (int kind = 0; kind < 3; ++kind)
      {
         BilinearForm legacy(&fes), pa(&fes);
         pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
         for (auto *form : {&legacy, &pa})
         {
            if (kind != 1) { form->AddDomainIntegrator(new MassIntegrator(one)); }
            if (kind != 0)
            {
               form->AddDomainIntegrator(new DiffusionIntegrator(kind == 2 ? dt : one));
            }
         }
         auto start = Clock::now();
         legacy.Assemble();
         legacy.Finalize();
         const double legacy_setup = elapsed(start);
         start = Clock::now();
         pa.Assemble();
         const double pa_setup = elapsed(start);
         Vector x(fes.GetVSize()), yl(x.Size()), yp(x.Size());
         for (int i = 0; i < x.Size(); ++i)
         {
            x[i] = std::sin(0.17 * i) + 0.3 * std::cos(0.071 * i);
         }
         for (int i = 0; i < 5; ++i) { legacy.Mult(x, yl); pa.Mult(x, yp); }
         Vector diff(yl);
         diff -= yp;
         const double error = diff.Norml2() / yl.Norml2();
         if (!std::isfinite(error) || error > 1e-10) { return 2; }
         const double pilot = std::min(batch(legacy, x, yl, 5), batch(pa, x, yp, 5));
         const int count = std::max(10, std::min(10000, int(0.05 / pilot)));
         std::vector<double> tl, tp;
         for (int sample = 0; sample < 5; ++sample)
         {
            if (sample % 2 == 0)
            {
               tl.push_back(batch(legacy, x, yl, count));
               tp.push_back(batch(pa, x, yp, count));
            }
            else
            {
               tp.push_back(batch(pa, x, yp, count));
               tl.push_back(batch(legacy, x, yl, count));
            }
         }
         std::sort(tl.begin(), tl.end());
         std::sort(tp.begin(), tp.end());
         const char *names[] = {"M", "K", "M+dtK"};
         std::cout << c[0] << ',' << c[1] << ',' << x.Size() << ',' << names[kind]
                   << ',' << legacy_setup * 1000 << ',' << pa_setup * 1000
                   << ',' << tl[2] * 1000 << ',' << tp[2] * 1000
                   << ',' << tl[2] / tp[2] << ',' << error
                   << ',' << tl.front() * 1000 << ',' << tl.back() * 1000
                   << ',' << tp.front() * 1000 << ',' << tp.back() * 1000
                   << ',' << count << std::endl;
      }
   }
}
