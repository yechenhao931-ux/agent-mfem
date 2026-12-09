"""MFEM integration checks for initial and body-source formulas."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from agent_mfem.acceptance_artifacts import read_series, sample_vtu
from agent_mfem.dsl import HeatDSL
from agent_mfem.probe import probe_field
from agent_mfem.runner import is_built, mfem_dir, probe_dsl


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/transient_heat_formula_2d.json"


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class FieldExpressionRuntimeTests(unittest.TestCase):
    def test_pdeagent_heat_basic_against_manufactured_field(self):
        dsl = HeatDSL.model_validate_json(EXAMPLE.read_text())
        points = [(0.5, 0.5), (0.31, 0.72), (0.0, 0.5)]
        with tempfile.TemporaryDirectory() as raw_dir:
            workdir = Path(raw_dir).resolve()
            run = probe_dsl(dsl, workdir, dump_solution=True, timeout=60)
            self.assertTrue(run.ok, run.compile_log + run.stderr)
            self.assertTrue(run.diag["converged"], run.diag)
            frames = dict(read_series(workdir, workdir / "heat_basic/heat_basic.pvd"))
            for time in (0.0, 0.02, 0.06, 0.1):
                with self.subTest(time=time):
                    temps = sample_vtu(frames[time], points, 2)
                    for (x, y), value in zip(points, temps):
                        expected = math.exp(-time) * math.sin(math.pi * x) * math.sin(math.pi * y)
                        self.assertAlmostEqual(value, expected, delta=0.005)
            final = probe_field(workdir / "heat_basic.mesh", workdir / "heat_basic.gf", points)
            for (x, y), value in zip(points, final):
                expected = math.exp(-0.1) * math.sin(math.pi * x) * math.sin(math.pi * y)
                self.assertAlmostEqual(value, expected, delta=0.001)

    def test_steady_spatial_source_uses_global_coordinates(self):
        raw = json.loads(EXAMPLE.read_text())
        raw["problem"]["type"] = "steady_heat"
        raw["domain"].update(dim=3, shape="box", size=[1, 1, 1], origin=[0, 0, 2],
                             mesh={"element": "hex", "resolution": [3, 3, 3]})
        raw["physics"].pop("initial_temperature")
        raw["physics"]["source"]["expression"] = "6*(z-2)"
        raw["physics"]["boundary"] = {
            face: {"type": "dirichlet", "temperature": 0} for face in ("bottom", "top")
        }
        raw["numerics"].pop("time")
        raw["numerics"]["fem"]["order"] = 3
        dsl = HeatDSL.from_dict(raw)
        points = [(0.27, 0.39, 2.21), (0.61, 0.13, 2.72)]
        with tempfile.TemporaryDirectory() as raw_dir:
            workdir = Path(raw_dir)
            run = probe_dsl(dsl, workdir, dump_solution=True, timeout=60)
            self.assertTrue(run.ok, run.compile_log + run.stderr)
            self.assertTrue(run.diag["converged"], run.diag)
            actual = probe_field(workdir / "heat_basic.mesh", workdir / "heat_basic.gf", points)
            for (_, _, z), value in zip(points, actual):
                relative_z = z - 2
                self.assertAlmostEqual(value, relative_z - relative_z**3, delta=1e-7)
