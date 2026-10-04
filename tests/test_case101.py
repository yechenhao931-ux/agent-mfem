"""Case101: perforated solid + moving surface slit, without live LLM requests."""
import csv
import json
import math
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from agent_mfem.agent.intent_parser import _FillSession
from agent_mfem.dsl import HeatDSL, build_mesh, render, sanity_check
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp, is_built, mfem_dir, probe_dsl
from scripts.compare_fields import _read_meta
from scripts.verify_case101 import (CAPACITY, CASE, EXAMPLE, check_history,
                                    exact_power, window_integral)


def _raw():
    return json.loads(EXAMPLE.read_text())


class Case101ContractTest(unittest.TestCase):
    def test_units_geometry_and_load_contract(self):
        raw = _raw()
        dsl = HeatDSL.from_dict(raw)
        self.assertEqual(dsl.domain.size, [20 / 100, 100 / 1000, 2 / 100])
        for hole, (x, y) in zip(dsl.domain.voids, ((50, 35), (100, 70), (150, 40))):
            self.assertEqual(hole.min, [(x-10)/1000, (y-15)/1000, 0])
            self.assertEqual(hole.max, [(x+10)/1000, (y+15)/1000, 0.02])
        region, = dsl.physics.regions
        self.assertEqual((region.conductivity, region.density, region.specific_heat),
                         (0.05 * 1000, 7.85 * 1000, 0.46 * 1000))
        source, = dsl.physics.surface_sources
        self.assertEqual((source.face, source.peak_flux, source.length, source.width),
                         ("top", 10 * 10000, 0.08, 0.015))
        self.assertEqual((source.angle_deg, source.edge_smoothing), (90, 0.005))
        self.assertEqual(source.center, [0.02, 0.05])
        self.assertEqual(source.velocity, [0.02, 0])
        self.assertEqual(source.active_time, [0, 8])
        self.assertEqual((dsl.numerics.time.dt, dsl.numerics.time.t_end), (0.1, 10))
        self.assertEqual(dsl.output.save_every, 5)
        self.assertEqual(dsl.domain.mesh.resolution, [60, 30, 6])
        self.assertEqual(dsl.numerics.fem.order, 1)
        self.assertEqual(dsl.physics.source.value, 0)
        self.assertTrue(all(b.type == "neumann" and b.flux == 0
                            for b in dsl.physics.boundary.values()))
        self.assertEqual(dsl.normalized(), HeatDSL.from_dict(dsl.normalized()).normalized())

    def test_no_underresolved_or_time_step_warning(self):
        report = sanity_check(HeatDSL.from_dict(_raw()))
        self.assertFalse([issue for issue in report.issues if issue.level in ("warning", "error")])

    def test_intent_tools_can_combine_all_holes_with_the_slit(self):
        raw = _raw()
        session = _FillSession(lambda _: self.fail("Unexpected question"))
        session.set_fields({"dim": 3, "size": [0.2, 0.1, 0.02], "resolution": [60, 30, 6],
                            "conductivity": 50, "density": 7850, "specific_heat": 460})
        for hole in raw["domain"]["voids"]:
            session.add_box_void(hole)
        source = dict(raw["physics"]["surface_sources"][0])
        source.pop("type")
        session.set_slit_surface_source(source)
        session.set_transient({"t_end": 10, "dt": 0.1, "initial_temperature": 20, "save_every": 5})
        for face in raw["physics"]["boundary"]:
            session.set_boundary({"face": face, "type": "neumann", "flux": 0})
        status, result = session.finalize()
        self.assertIsNotNone(result, status)
        self.assertEqual([hole.model_dump() for hole in result.dsl.domain.voids], raw["domain"]["voids"])
        self.assertEqual(result.dsl.physics.surface_sources[0].model_dump(),
                         HeatDSL.from_dict(raw).physics.surface_sources[0].model_dump())
        self.assertEqual(result.dsl.domain.mesh.element, "tet")
        code = render(result.dsl).code
        self.assertIn("mk_slit_0[6 - 1] = 1", code)
        self.assertIn("BoundaryLFIntegrator(qslit_0), mk_slit_0", code)
        self.assertIn("qslit_0.SetTime(n * dt)", code)
        self.assertNotIn("DomainLFIntegrator(qslit_0)", code)


class Case101OracleTest(unittest.TestCase):
    def test_exact_window_matches_independent_numerical_integral(self):
        # Simpson quadrature of the ORIGINAL tanh expression, not its primitive.
        for center in (0.02, 0.05, 0.1, 0.15, 0.18):
            for a, b in ((0, 0.2), (0.04, 0.06), (0.09, 0.11), (0.14, 0.16)):
                n, width, eps = 1000, 0.015, 0.005
                dx = (b-a) / n
                def f(x):
                    return 0.5 * (math.tanh((x-center+width/2)/eps)
                                  - math.tanh((x-center-width/2)/eps))
                numeric = dx/3 * (f(a) + f(b) + sum(
                    (4 if i % 2 else 2) * f(a+i*dx) for i in range(1, n)))
                self.assertAlmostEqual(window_integral(a, b, center, width), numeric, delta=1e-10)

    def test_three_hole_crossings_remove_power_and_switch_off_is_exact(self):
        for t in (1.5, 4, 6.5):
            self.assertGreater(exact_power(t), 0)
            self.assertGreater(exact_power(t, perforated=False) - exact_power(t), 25)
        self.assertGreater(exact_power(0), 0)
        self.assertGreater(exact_power(8), 0)
        self.assertEqual(exact_power(8.00001), 0)
        self.assertEqual(exact_power(-0.001), 0)

    def test_history_oracle_rejects_energy_conserving_fictitious_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for perforated in (True, False):
                path = Path(tmp) / "history.csv"
                with path.open("w") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["time_s", "power_W", "injected_energy_J", "stored_energy_J",
                                     "mean_temperature_C", "variance_K2", "min_C", "max_C"])
                    energy = 0.0
                    for i in range(101):
                        t = i * 0.1
                        power = exact_power(t, perforated=perforated) if i else 0
                        energy += 0.1 * power
                        variance = t if t <= 8 else 8 * math.exp(8-t)
                        writer.writerow([t, power, energy, energy, 20+energy/CAPACITY,
                                         variance, 20, 22])
                if perforated:
                    self.assertTrue(check_history(path, 0.1)["source_off_variance_decreases"])
                else:
                    with self.assertRaisesRegex(RuntimeError, "Slit/energy oracle failed"):
                        check_history(path, 0.1)


@unittest.skipUnless(shutil.which(gmsh_bin()) and is_built(mfem_dir()), "Gmsh/MFEM unavailable")
class Case101IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="case101_test_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        shutil.copyfile(CASE / "reference.cpp", cls.work / "reference.cpp")
        ok, log, cls.binary = compile_cpp(cls.work / "reference.cpp")
        if not ok:
            raise RuntimeError(log)
        cls.mesh = cls.work / "holes.msh"
        result = subprocess.run([gmsh_bin(), str(CASE / "holes.geo"), "-3", "-format", "msh22",
                                 "-v", "2", "-o", str(cls.mesh)], capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def test_reference_energy_and_switch_off_history(self):
        work = self.work / "energy"
        work.mkdir()
        result = subprocess.run([str(self.binary), "-m", str(self.mesh), "-o", "1", "-dt", "0.1"],
                                cwd=work, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        checks = check_history(work / "history.csv", 0.1)
        self.assertLess(checks["max_energy_error_vs_exact_BE"], 1e-5)
        self.assertGreater(checks["final_mean_temperature_C"], 20)
        self.assertEqual(float(_read_meta(work / "ref.gf")["t_end"]), 10)

    def test_missing_hole_is_rejected_before_solving(self):
        raw = _raw()
        raw["domain"]["voids"].pop()
        mesh = build_mesh(HeatDSL.from_dict(raw), self.work / "missing_hole")
        result = subprocess.run([str(self.binary), "-m", str(mesh), "-check", "1"],
                                cwd=self.work, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse((self.work / "ref.gf").exists())

    def test_generated_solver_heats_solid_and_keeps_openings_empty(self):
        raw = _raw()
        raw["numerics"]["time"]["t_end"] = 0.2  # Short integration smoke test.
        work = self.work / "generated"
        report = probe_dsl(HeatDSL.from_dict(raw), work, name="solver", dump_solution=True, timeout=120)
        self.assertTrue(report.ok, report.compile_log or report.stderr or report.stdout)
        self.assertTrue(report.diag["converged"])
        self.assertEqual(report.diag["nonfinite_nodes"], 0)
        self.assertGreater(report.diag["T_max"], 20)
        frames = ET.parse(work / "case101" / "case101.pvd").getroot().findall(".//DataSet")
        self.assertEqual([float(frame.attrib["timestep"]) for frame in frames], [0, 0.2])
        gf = work / "case101.gf"
        self.assertEqual(float(_read_meta(gf)["t_end"]), 0.2)
        points = [[(hole["min"][0]+hole["max"][0])/2, (hole["min"][1]+hole["max"][1])/2, z]
                  for hole in raw["domain"]["voids"] for z in (0, 0.01, 0.02)]
        self.assertEqual(probe_field(gf.with_suffix(".mesh"), gf, points), [None] * len(points))
        result = subprocess.run([str(self.binary), "-m", str(work / "holes.msh"), "-check", "1"],
                                cwd=work, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
