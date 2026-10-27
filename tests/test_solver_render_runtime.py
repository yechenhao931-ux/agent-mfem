"""Compile and execute every advertised solver against the local MFEM build."""
from pathlib import Path
import tempfile
import unittest

from agent_mfem.dsl import HeatDSL
from agent_mfem.probe import probe_field
from agent_mfem.runner import is_built, mfem_dir, probe_dsl
from tests.test_review_recovery import case115


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class SolverRuntimeTests(unittest.TestCase):
    def test_all_solvers_compile_and_solve_steady_and_transient_heat(self):
        for kind in ("steady_heat", "transient_heat"):
            for solver in ("cg", "gmres", "bicgstab"):
                with self.subTest(kind=kind, solver=solver), tempfile.TemporaryDirectory() as tmp:
                    raw = case115().normalized()
                    raw["problem"]["type"] = kind
                    raw["domain"]["size"] = [1., .5]
                    raw["domain"]["mesh"]["resolution"] = [8, 4]
                    raw["physics"]["material"].update(conductivity=1., density=1., specific_heat=1.)
                    raw["physics"]["boundary"]["top"] = {"type": "neumann", "flux": 0.}
                    raw["numerics"]["solver"].update(type=solver, tol=1e-12)
                    if kind == "transient_heat":
                        raw["numerics"]["time"] = {"dt": .05, "t_end": .1}
                        raw["physics"]["initial_temperature"] = 20.
                    dsl = HeatDSL.from_dict(raw)
                    work = Path(tmp)
                    result = probe_dsl(dsl, work, name="solver", dump_solution=True, timeout=30)
                    self.assertTrue(result.compile_ok, result.compile_log)
                    self.assertTrue(result.ok, result.stderr)
                    self.assertTrue(result.diag["converged"], result.diag)
                    self.assertEqual(result.diag["nonfinite_nodes"], 0)
                    if kind == "steady_heat":
                        values = probe_field(work/"case115.mesh", work/"case115.gf", [[.25,.25],[.75,.25]], timeout=30)
                        for value, expected in zip(values, [80., 40.]):
                            self.assertAlmostEqual(value, expected, places=6)

    def test_case115_bicgstab_candidate_reaches_runtime(self):
        dsl = case115()
        dsl.numerics.solver.type = "bicgstab"
        dsl.numerics.solver.max_iter = 5000
        dsl.numerics.solver.tol = 1e-9
        with tempfile.TemporaryDirectory() as tmp:
            result = probe_dsl(dsl, Path(tmp), name="solver", timeout=60)
        self.assertTrue(result.compile_ok, result.compile_log)
        self.assertEqual(result.phase, "done", result.stderr)
        self.assertIsNotNone(result.diag)
