#pragma once
#include "mfem.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <set>
#include <string>

namespace case120
{
// Geometry in metres. The audit receives only the candidate mesh.
struct AuditBox
{
   const char *name;
   double lo[3], hi[3];
   int wall_axes;

   bool contains(const double *p, double tolerance) const
   {
      for (int d = 0; d < 3; ++d)
      {
         if (!(p[d] >= lo[d] - tolerance && p[d] <= hi[d] + tolerance)) { return false; }
      }
      return true;
   }
};

inline bool audit_mesh(mfem::Mesh &mesh, std::ostream &out)
{
   if (mesh.Dimension() != 3 || mesh.SpaceDimension() != 3 || !mesh.GetNE())
   {
      out << "{\"pass\":false,\"errors\":[\"expected_nonempty_3d_mesh\"]}\n";
      return false;
   }
   const AuditBox boxes[] = {
      {"outer", {0, 0, 0}, {.120, .080, .020}, 3},
      {"through_A", {.018, .020, 0}, {.034, .032, .020}, 2},
      {"cavity_B", {.078, .044, .004}, {.094, .056, .016}, 3}
   };
   const double tolerance = 1e-9;
   std::set<std::string> errors;
   double volume = 0, area[3][3][2] = {};

   // Test the two skins and mid-plane under each footprint. Invert every
   // plausible element rather than assuming the nearest element owns a point.
   const double probes[][3] = {
      {.0251, .0263, .002}, {.0251, .0263, .010}, {.0251, .0263, .018},
      {.0851, .0503, .002}, {.0851, .0503, .010}, {.0851, .0503, .018}
   };
   const char *probe_names[] = {"A_low", "A_mid", "A_high", "B_low", "B_mid", "B_high"};
   const bool expected_solid[] = {false, false, false, true, false, true};
   bool solid[6] = {};
   mfem::Array<int> vertices;
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      const double element_volume = mesh.GetElementVolume(e);
      if (!(element_volume > 0)) { errors.insert("invalid_element_volume"); }
      volume += element_volume;
      mesh.GetElementVertices(e, vertices);
      AuditBox bounds = {"", {}, {}, 3};
      std::copy_n(mesh.GetVertex(vertices[0]), 3, bounds.lo);
      std::copy_n(bounds.lo, 3, bounds.hi);
      for (int v : vertices)
      {
         const double *p = mesh.GetVertex(v);
         if (!boxes[0].contains(p, tolerance)) { errors.insert("vertex_outside_plate"); }
         for (int d = 0; d < 3; ++d)
         {
            bounds.lo[d] = std::min(bounds.lo[d], p[d]);
            bounds.hi[d] = std::max(bounds.hi[d], p[d]);
         }
      }
      mfem::ElementTransformation *tr = mesh.GetElementTransformation(e);
      for (int i = 0; i < 6; ++i)
      {
         if (solid[i] || (tr->Order() == 1 && !bounds.contains(probes[i], tolerance))) { continue; }
         mfem::Vector query(3);
         std::copy_n(probes[i], 3, query.GetData());
         mfem::InverseElementTransformation inverse(tr);
         mfem::IntegrationPoint ip;
         solid[i] = inverse.Transform(query, ip) == mfem::InverseElementTransformation::Inside;
      }
   }
   if (!(std::abs(volume - .000185856) < 2e-11)) { errors.insert("solid_volume"); }
   for (int i = 0; i < 6; ++i)
   {
      if (solid[i] != expected_solid[i]) { errors.insert(std::string("occupancy_") + probe_names[i]); }
   }

   // Use volume adjacency to find the actual boundary. A missing boundary
   // element or a tag on an interior face cannot substitute for a cavity wall.
   mfem::Array<int> boundary_count(mesh.GetNumFaces());
   boundary_count = 0;
   for (int i = 0; i < mesh.GetNBE(); ++i)
   {
      const int f = mesh.GetBdrElementFaceIndex(i);
      if (f < 0 || f >= boundary_count.Size()) { errors.insert("orphan_boundary_element"); }
      else { ++boundary_count[f]; }
   }
   for (int f = 0; f < mesh.GetNumFaces(); ++f)
   {
      int first, second;
      mesh.GetFaceElements(f, &first, &second);
      if (first < 0) { errors.insert("orphan_face"); continue; }
      if (second >= 0) { continue; }
      if (boundary_count[f] != 1) { errors.insert("missing_or_duplicate_boundary_element"); }
      mesh.GetFaceVertices(f, vertices);
      int group = -1, axis = 0, side = 0;
      for (int g = 0; g < 3; ++g)
      {
         const AuditBox &b = boxes[g];
         for (int d = 0; d < b.wall_axes; ++d)
         {
            for (int s = 0; s < 2; ++s)
            {
               const double plane = s ? b.hi[d] : b.lo[d];
               bool on_patch = true;
               for (int v : vertices)
               {
                  const double *p = mesh.GetVertex(v);
                  on_patch &= b.contains(p, tolerance) && std::abs(p[d] - plane) < tolerance;
               }
               if (on_patch) { group = g; axis = d; side = s; }
            }
         }
      }
      if (group < 0) { errors.insert("unexpected_boundary_surface"); continue; }
      mfem::ElementTransformation *tr = mesh.GetFaceTransformation(f);
      const mfem::IntegrationRule &rule = mfem::IntRules.Get(
         mesh.GetFaceGeometry(f), std::max(2, tr->OrderW() + 2));
      for (int i = 0; i < rule.GetNPoints(); ++i)
      {
         const mfem::IntegrationPoint &ip = rule.IntPoint(i);
         mfem::Vector p(3);
         tr->Transform(ip, p);
         const AuditBox &b = boxes[group];
         if (!b.contains(p.GetData(), tolerance) ||
             std::abs(p[axis] - (side ? b.hi[axis] : b.lo[axis])) > tolerance)
         { errors.insert("nonplanar_boundary_patch"); }
         tr->SetIntPoint(&ip);
         area[group][axis][side] += ip.weight * tr->Weight();
      }
   }
   auto number = [&out](double x)
   {
      if (std::isfinite(x)) { out << std::setprecision(14) << x; }
      else { out << "null"; }
   };
   out << "{\"solid_volume_m3\":";
   number(volume);
   out << ",\"boundary_areas_m2\":{";
   for (int g = 0; g < 3; ++g)
   {
      const AuditBox &b = boxes[g];
      for (int d = 0; d < b.wall_axes; ++d)
      {
         int u = (d + 1) % 3, v = (d + 2) % 3;
         double expected = (b.hi[u] - b.lo[u]) * (b.hi[v] - b.lo[v]);
         if (g == 0 && d == 2) { expected -= .016 * .012; }
         for (int s = 0; s < 2; ++s)
         {
            const std::string name = std::string(b.name) + "_" + "xyz"[d] + (s ? "_max" : "_min");
            if (!(std::abs(area[g][d][s] - expected) < 1e-9)) { errors.insert("area_" + name); }
            if (g || d || s) { out << ','; }
            out << '"' << name << "\":";
            number(area[g][d][s]);
         }
      }
   }
   out << "},\"solid_probes\":{";
   for (int i = 0; i < 6; ++i)
   {
      if (i) { out << ','; }
      out << '"' << probe_names[i] << "\":" << (solid[i] ? "true" : "false");
   }
   out << "},\"pass\":" << (errors.empty() ? "true" : "false") << ",\"errors\":[";
   for (auto it = errors.begin(); it != errors.end(); ++it)
   {
      if (it != errors.begin()) { out << ','; }
      out << '"' << *it << '"';
   }
   out << "]}\n";
   return errors.empty();
}
} // namespace case120
