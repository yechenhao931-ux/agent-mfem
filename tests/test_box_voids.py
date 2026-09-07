"""Box subtraction: reject unsupported geometry and check the actual Gmsh mesh.

The mesh checks integrate tetrahedron volumes and boundary triangle areas,
independently of the generator's volume/surface identifiers. Gmsh/MFEM checks
skip only if their local dependencies are unavailable.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from agent_mfem.dsl import HeatDSL, build_geo, build_mesh
from agent_mfem.dsl.faces import FACE_ATTR
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.runner import is_built, mfem_dir, probe_dsl

ROOT = Path(__file__).resolve().parent.parent
HAS_GMSH = shutil.which(gmsh_bin()) is not None


def _raw() -> dict:
    return json.loads((ROOT / "examples/steady_heat_box_void_3d.json").read_text())


def _mesh_stats(path: Path) -> dict:
    """Read MSH 2.2 linear tets/triangles without relying on the geometry code."""
    lines = path.read_text().splitlines()
    ni = lines.index("$Nodes")
    nodes = {}
    for line in lines[ni + 2:ni + 2 + int(lines[ni + 1])]:
        parts = line.split()
        nodes[int(parts[0])] = tuple(map(float, parts[1:]))
    sub = lambda a, b: tuple(x - y for x, y in zip(a, b))
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))

    def cross(a, b):
        return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

    volumes = defaultdict(float)
    areas = defaultdict(float)
    boundary_points = defaultdict(list)
    centers = []
    types = Counter()
    ei = lines.index("$Elements")
    for line in lines[ei + 2:ei + 2 + int(lines[ei + 1])]:
        parts = list(map(int, line.split()))
        typ, ntags, attr = parts[1:4]
        types[typ] += 1
        points = [nodes[n] for n in parts[3 + ntags:]]
        if typ == 4:
            a, b, c, d = points
            volumes[attr] += abs(dot(sub(b, a), cross(sub(c, a), sub(d, a)))) / 6
            centers.append(tuple(sum(p[j] for p in points) / 4 for j in range(3)))
        elif typ == 2:
            a, b, c = points
            n = cross(sub(b, a), sub(c, a))
            areas[attr] += math.sqrt(dot(n, n)) / 2
            boundary_points[attr].extend(points)
    return {"volumes": volumes, "areas": areas, "boundary_points": boundary_points,
            "centers": centers, "types": types}


class BoxVoidSchemaTest(unittest.TestCase):
    def test_material_and_source_normalize_without_losing_physics(self):
        raw = _raw()
        raw["physics"]["source"] = {"value": 12.0}
        raw["physics"]["material"].update(density=2200, specific_heat=740)
        dsl = HeatDSL.from_dict(raw)
        region, = dsl.physics.regions
        self.assertEqual((region.conductivity, region.source, region.density, region.specific_heat),
                         (50, 12, 2200, 740))
        self.assertIsNone(dsl.physics.material)
        self.assertEqual(HeatDSL.from_dict(dsl.normalized()).normalized(), dsl.normalized())

    def test_explicit_single_region_is_supported(self):
        raw = _raw()
        raw["physics"].pop("material")
        raw["physics"]["regions"] = [{"name": "steel", "conductivity": 50,
                                       "box": [0, 0, 0, 0.2, 0.1, 0.02]}]
        self.assertEqual(HeatDSL.from_dict(raw).physics.regions[0].name, "steel")
        raw["physics"]["regions"][0]["box"][3] = 0.1
        with self.assertRaisesRegex(ValidationError, "match the outer domain"):
            HeatDSL.from_dict(raw)

    def test_backend_and_element_cannot_silently_ignore_voids(self):
        for patch in [{"backend": "builtin"}, {"geometry": "file", "geo_file": "unused.geo"},
                      {"element": "hex"}]:
            with self.subTest(patch=patch), self.assertRaises(ValidationError):
                raw = _raw()
                raw["domain"]["mesh"].update(patch)
                HeatDSL.from_dict(raw)
        raw = _raw()
        raw["domain"].update(dim=2, shape="rectangle", size=[0.2, 0.1], origin=[0, 0])
        raw["domain"]["mesh"].update(element="tri", resolution=[20, 10])
        with self.assertRaisesRegex(ValidationError, "requires a 3D box"):
            HeatDSL.from_dict(raw)

    def test_invalid_corners_and_unknown_void_fields_are_rejected(self):
        for patch in [{"min": [0.08, 0.03]}, {"max": [0.08, 0.07, 0.015]},
                      {"max": [0.07, 0.07, 0.015]}, {"min": [float("nan"), 0.03, 0.005]},
                      {"max": [float("inf"), 0.07, 0.015]}, {"radius": 0.01}]:
            with self.subTest(patch=patch), self.assertRaises(ValidationError):
                raw = _raw()
                raw["domain"]["voids"][0].update(patch)
                HeatDSL.from_dict(raw)

    def test_outside_open_and_sub_tolerance_voids_are_rejected(self):
        for patch in [{"min": [-0.01, 0.03, 0.005]}, {"min": [0, 0.03, 0.005]},
                      {"min": [1e-7, 0.03, 0.005]}, {"max": [0.12, 0.07, 0.005001]}]:
            with self.subTest(patch=patch), self.assertRaises(ValidationError):
                raw = _raw()
                raw["domain"]["voids"][0].update(patch)
                HeatDSL.from_dict(raw)

    def test_overlap_and_touching_are_rejected(self):
        for low_x in [0.09, 0.12, 0.1200001]:
            raw = _raw()
            raw["domain"]["voids"].append({"name": "cavity2", "min": [low_x, 0.03, 0.005],
                                             "max": [0.16, 0.07, 0.015]})
            with self.subTest(low_x=low_x), self.assertRaisesRegex(ValidationError, "overlap, touch"):
                HeatDSL.from_dict(raw)

    def test_z_through_hole_is_supported_and_roundtrips(self):
        raw = _raw()
        raw["domain"]["voids"][0].update(min=[0.08, 0.03, 0], max=[0.12, 0.07, 0.02])
        dsl = HeatDSL.from_dict(raw)
        self.assertEqual(dsl.domain.voids[0].min[2], 0)
        self.assertEqual(dsl.domain.voids[0].max[2], 0.02)
        self.assertEqual(HeatDSL.from_dict(dsl.normalized()).normalized(), dsl.normalized())

    def test_one_sided_and_sideways_openings_remain_rejected(self):
        for low, high in [([0.08, 0.03, 0], [0.12, 0.07, 0.015]),
                          ([0.08, 0.03, 0.005], [0.12, 0.07, 0.02]),
                          ([0.08, 0.03, -0.001], [0.12, 0.07, 0.021]),
                          ([0.08, 0.03, 1e-7], [0.12, 0.07, 0.02]),
                          ([0, 0.03, 0.005], [0.2, 0.07, 0.015]),
                          ([0.08, 0, 0.005], [0.12, 0.1, 0.015]),
                          ([0, 0.03, 0], [0.12, 0.07, 0.02])]:
            raw = _raw()
            raw["domain"]["voids"][0].update(min=low, max=high)
            with self.subTest(low=low, high=high), self.assertRaises(ValidationError):
                HeatDSL.from_dict(raw)

    def test_duplicate_reserved_and_unsafe_names_are_rejected(self):
        for name in ["top", "bad-name", 'x"; Exit;', "中文"]:
            raw = _raw()
            raw["domain"]["voids"][0]["name"] = name
            with self.subTest(name=name), self.assertRaises(ValidationError):
                HeatDSL.from_dict(raw)
        raw = _raw()
        raw["domain"]["voids"].append(copy.deepcopy(raw["domain"]["voids"][0]))
        with self.assertRaisesRegex(ValidationError, "names must be unique"):
            HeatDSL.from_dict(raw)

    def test_multimaterial_and_gaussian_are_explicitly_rejected(self):
        raw = _raw()
        raw["physics"]["regions"] = [{"name": "a", "conductivity": 1},
                                        {"name": "b", "conductivity": 2}]
        with self.assertRaisesRegex(ValidationError, "single material region"):
            HeatDSL.from_dict(raw)
        raw = _raw()
        raw["physics"]["source"] = {"type": "gaussian", "amplitude": 10,
                                       "sigma": 0.01, "center": [0.1, 0.05, 0.01]}
        with self.assertRaisesRegex(ValidationError, "not gaussian"):
            HeatDSL.from_dict(raw)

    def test_cavity_custom_boundary_is_not_silently_ignored(self):
        raw = _raw()
        raw["physics"]["boundary"]["cavity1"] = {"type": "dirichlet", "temperature": 20}
        with self.assertRaisesRegex(ValidationError, "invalid faces"):
            HeatDSL.from_dict(raw)

    def test_existing_geometries_still_use_the_existing_generator(self):
        for path in ROOT.joinpath("examples").glob("*.json"):
            with self.subTest(example=path.name):
                dsl = HeatDSL.from_dict(json.loads(path.read_text()))
                if dsl.domain.mesh.backend == "gmsh" and not dsl.domain.voids:
                    self.assertNotIn("BooleanDifference", build_geo(dsl))


@unittest.skipUnless(HAS_GMSH, "Gmsh CLI unavailable")
class BoxVoidMeshTest(unittest.TestCase):
    def _check_mesh(self, raw):
        dsl = HeatDSL.from_dict(raw)
        with tempfile.TemporaryDirectory(prefix="test_box_void_") as work:
            stats = _mesh_stats(build_mesh(dsl, work))
        dom = dsl.domain
        through = [v for v in dom.voids
                   if v.min[2] == dom.origin[2] and v.max[2] == dom.origin[2] + dom.size[2]]
        expected = math.prod(dom.size) - sum(math.prod(b-a for a,b in zip(v.min,v.max))
                                            for v in dom.voids)
        self.assertEqual(set(stats["volumes"]), {1})
        self.assertTrue(math.isclose(stats["volumes"][1], expected, rel_tol=1e-9))
        self.assertEqual(set(stats["types"]), {2, 4})
        self.assertEqual(set(stats["areas"]), set(range(1, 7 + len(dom.voids))))
        # Exterior attributes must still identify the correct coordinate planes.
        locations = {"left": (0, 0), "right": (0, 1), "front": (1, 0),
                     "back": (1, 1), "bottom": (2, 0), "top": (2, 1)}
        for face, (axis, side) in locations.items():
            attr = FACE_ATTR[3][face]
            coord = dom.origin[axis] + side * dom.size[axis]
            self.assertTrue(all(abs(p[axis] - coord) < 1e-9 for p in stats["boundary_points"][attr]))
            area = math.prod(s for a, s in enumerate(dom.size) if a != axis)
            if axis == 2:
                area -= sum((v.max[0]-v.min[0])*(v.max[1]-v.min[1]) for v in through)
            self.assertTrue(math.isclose(stats["areas"][attr], area, rel_tol=1e-9))
        for i, void in enumerate(dom.voids, start=7):
            x, y, z = [b-a for a,b in zip(void.min,void.max)]
            area = 2*(x*z+y*z) if void in through else 2*(x*y+x*z+y*z)
            self.assertTrue(math.isclose(stats["areas"][i], area, rel_tol=1e-9))
            if void in through:
                self.assertTrue(all(any(abs(p[a]-side) < 1e-9
                                        for a in (0, 1) for side in (void.min[a], void.max[a]))
                                    for p in stats["boundary_points"][i]))
            self.assertFalse(any(all(lo+1e-10 < p[a] < hi-1e-10
                                     for a,(lo,hi) in enumerate(zip(void.min,void.max)))
                                 for p in stats["centers"]))
            self.assertTrue(all(all(lo-1e-9 <= p[a] <= hi+1e-9
                                    for a,(lo,hi) in enumerate(zip(void.min,void.max)))
                                for p in stats["boundary_points"][i]))

    def test_thin_plate_with_one_cavity(self):
        self._check_mesh(_raw())

    def test_thin_plate_with_z_through_hole(self):
        raw = _raw()
        raw["domain"]["voids"][0].update(min=[0.08, 0.03, 0], max=[0.12, 0.07, 0.02])
        self._check_mesh(raw)

    def test_translated_mixture_of_through_holes_and_closed_cavity(self):
        raw = _raw()
        raw["domain"]["voids"] = [
            {"name": "hole1", "min": [0.02, 0.03, 0], "max": [0.06, 0.07, 0.02]},
            {"name": "closed", "min": [0.08, 0.03, 0.005], "max": [0.12, 0.07, 0.015]},
            {"name": "hole2", "min": [0.14, 0.03, 0], "max": [0.18, 0.07, 0.02]},
        ]
        shift = [1.25, -0.5, 2.0]
        raw["domain"]["origin"] = shift
        for void in raw["domain"]["voids"]:
            for key in ("min", "max"):
                void[key] = [v + s for v, s in zip(void[key], shift)]
        self._check_mesh(raw)

    def test_translated_domain_with_two_cavities(self):
        raw = _raw()
        raw["domain"]["voids"] = [
            {"name": "cavity1", "min": [0.03, 0.03, 0.005], "max": [0.07, 0.07, 0.015]},
            {"name": "cavity2", "min": [0.13, 0.03, 0.005], "max": [0.17, 0.07, 0.015]},
        ]
        shift = [1.25, -0.5, 2.0]
        raw["domain"]["origin"] = shift
        for void in raw["domain"]["voids"]:
            for key in ("min", "max"):
                void[key] = [v + s for v, s in zip(void[key], shift)]
        self._check_mesh(raw)

    def test_higher_mesh_resolution_increases_tetrahedron_count(self):
        counts = []
        for factor in [1, 2]:
            raw = _raw()
            raw["domain"]["mesh"]["resolution"] = [factor*n for n in [20, 10, 2]]
            with tempfile.TemporaryDirectory(prefix="test_box_void_density_") as work:
                counts.append(_mesh_stats(build_mesh(HeatDSL.from_dict(raw), work))["types"][4])
        self.assertGreater(counts[1], counts[0])

    @unittest.skipUnless(is_built(mfem_dir()), "MFEM library unavailable")
    def test_mfem_solves_generated_mesh_with_adiabatic_cavity(self):
        with tempfile.TemporaryDirectory(prefix="test_box_void_solve_") as work:
            report = probe_dsl(HeatDSL.from_dict(_raw()), work, timeout=60)
        self.assertTrue(report.ok, report.compile_log or report.stderr or report.stdout)
        self.assertTrue(report.diag["converged"])
        self.assertEqual(report.diag["num_bdr_attr"], 7)
        self.assertEqual(report.diag["nonfinite_nodes"], 0)
        self.assertGreaterEqual(report.diag["T_min"], 20 - 1e-6)
        self.assertLessEqual(report.diag["T_max"], 100 + 1e-6)

    @unittest.skipUnless(is_built(mfem_dir()), "MFEM library unavailable")
    def test_transient_uniform_heating_preserves_material_and_source(self):
        # All walls adiabatic: T(t) = T0 + f*t/(rho*c), also on a hollow solid.
        raw = _raw()
        raw["problem"]["type"] = "transient_heat"
        raw["physics"].update(boundary={}, initial_temperature=20, source={"value": 20000})
        raw["physics"]["material"].update(density=1000, specific_heat=1000)
        raw["numerics"]["time"] = {"dt": 0.1, "t_end": 0.2}
        with tempfile.TemporaryDirectory(prefix="test_box_void_transient_") as work:
            report = probe_dsl(HeatDSL.from_dict(raw), work, timeout=60)
        self.assertTrue(report.ok, report.compile_log or report.stderr or report.stdout)
        self.assertTrue(report.diag["converged"])
        self.assertEqual(report.diag["nonfinite_nodes"], 0)
        expected = 20 + 20000 * 0.2 / (1000 * 1000)
        self.assertAlmostEqual(report.diag["T_min"], expected, places=5)
        self.assertAlmostEqual(report.diag["T_max"], expected, places=5)


if __name__ == "__main__":
    unittest.main()
