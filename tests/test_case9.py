"""Case9 contracts: transient multi-hole intent, independent geometry, saved fields."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_mfem.agent.intent_parser import _FillSession
from agent_mfem.dsl import HeatDSL, build_mesh
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp, is_built, mfem_dir, probe_dsl
from scripts.compare_fields import _read_meta

ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "case" / "case9"


def _raw():
    return json.loads((ROOT / "examples" / "transient_heat_multi_through_holes_3d.json").read_text())


class Case9ContractTest(unittest.TestCase):
    def test_schema_preserves_three_voids_and_thermal_inertia(self):
        dsl = HeatDSL.from_dict(_raw())
        self.assertEqual(dsl.problem.type, "transient_heat")
        self.assertEqual([v.name for v in dsl.domain.voids], ["hole1", "hole2", "hole3"])
        self.assertTrue(all(v.min[2] == 0 and v.max[2] == 0.02 for v in dsl.domain.voids))
        region, = dsl.physics.regions
        self.assertEqual((region.conductivity, region.density, region.specific_heat), (50, 7850, 460))
        self.assertEqual((dsl.numerics.time.dt, dsl.numerics.time.t_end), (1, 200))
        self.assertEqual(dsl.normalized(), HeatDSL.from_dict(dsl.normalized()).normalized())

    def test_intent_tools_preserve_all_holes_and_transient_settings(self):
        session = _FillSession(lambda _: self.fail("Unexpected question"))
        for void in _raw()["domain"]["voids"]:
            session.add_box_void(void)
        session.set_fields({"dim": 3, "size": [0.2, 0.1, 0.02], "resolution": [40, 20, 4],
                            "conductivity": 50, "density": 7850, "specific_heat": 460})
        session.set_transient({"t_end": 200, "dt": 1, "initial_temperature": 20, "save_every": 10})
        session.set_boundary({"face": "left", "type": "dirichlet", "temperature": 100})
        session.set_boundary({"face": "right", "type": "dirichlet", "temperature": 20})
        message, result = session.finalize()
        self.assertIsNotNone(result, message)
        self.assertEqual(result.dsl.problem.type, "transient_heat")
        self.assertEqual([v.model_dump() for v in result.dsl.domain.voids], _raw()["domain"]["voids"])
        self.assertEqual(result.dsl.domain.mesh.element, "tet")
        self.assertEqual(result.dsl.output.save_every, 10)


@unittest.skipUnless(shutil.which(gmsh_bin()) and is_built(mfem_dir()), "Gmsh/MFEM unavailable")
class Case9IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="case9_test_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        shutil.copyfile(CASE / "reference.cpp", cls.work / "reference.cpp")
        ok, log, cls.binary = compile_cpp(cls.work / "reference.cpp")
        if not ok:
            raise RuntimeError(log)

    def _check(self, mesh, expected=0):
        result = subprocess.run([str(self.binary), "-m", str(mesh), "-check", "1"],
                                cwd=self.work, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        self.assertFalse((self.work / "ref.gf").exists())

    def test_hand_written_and_generated_geometry_both_pass(self):
        mesh = self.work / "reference.msh"
        result = subprocess.run([gmsh_bin(), str(CASE / "holes.geo"), "-3", "-format", "msh22",
                                 "-v", "2", "-o", str(mesh)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self._check(mesh)
        self._check(build_mesh(HeatDSL.from_dict(_raw()), self.work / "generated"))

    def test_missing_closed_and_displaced_holes_are_rejected(self):
        for kind in ("missing", "closed", "displaced"):
            raw = _raw()
            raw["domain"]["mesh"]["resolution"] = [20, 10, 2]
            if kind == "missing":
                raw["domain"]["voids"].pop()
            elif kind == "closed":
                raw["domain"]["voids"][1]["min"][2] = 0.005
                raw["domain"]["voids"][1]["max"][2] = 0.015
            else:
                for key in ("min", "max"):
                    raw["domain"]["voids"][1][key][1] -= 0.01
            with self.subTest(kind=kind):
                self._check(build_mesh(HeatDSL.from_dict(raw), self.work / kind), expected=2)

    def test_transient_solution_keeps_holes_empty_and_declares_time(self):
        raw = _raw()
        raw["numerics"]["time"]["t_end"] = 2
        work = self.work / "transient"
        report = probe_dsl(HeatDSL.from_dict(raw), work, dump_solution=True, timeout=60)
        self.assertTrue(report.ok, report.compile_log or report.stderr or report.stdout)
        self.assertTrue(report.diag["converged"])
        self.assertEqual(report.diag["num_bdr_attr"], 9)
        self.assertEqual(report.diag["nonfinite_nodes"], 0)
        gf = work / "case9.gf"
        self.assertEqual(_read_meta(gf)["problem"], "transient_heat")
        self.assertEqual(float(_read_meta(gf)["t_end"]), 2)
        points = [[(v["min"][0]+v["max"][0])/2, (v["min"][1]+v["max"][1])/2, z]
                  for v in raw["domain"]["voids"] for z in (0, 0.01, 0.02)]
        self.assertEqual(probe_field(gf.with_suffix(".mesh"), gf, points), [None] * len(points))


if __name__ == "__main__":
    unittest.main()
