"""Case114 protocol invariants; real MFEM verification lives in verify_case114.py."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from unittest.mock import patch
from types import SimpleNamespace

from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.result_review import evidence_for, signature
from agent_mfem.runner import RunReport
from scripts.verify_case114 import POLICY, VARIANTS, check_export, field_error, initial_dsl, variant_dsl


class Case114Tests(unittest.TestCase):
    def test_interface_geometry_units_and_default_budget(self):
        dsl = initial_dsl()
        self.assertEqual(dsl.domain.size, [.1, .1])
        self.assertEqual(dsl.domain.mesh.resolution, [224, 224])
        self.assertEqual(dsl.numerics.solver.max_iter, 1000)
        self.assertEqual(dsl.physics.regions[0].conductivity, .02)
        inserts = dsl.physics.regions[1:]
        self.assertEqual(len(inserts), 9)
        self.assertEqual({tuple(r.box[:2]) for r in inserts},
                         {(x, y) for x in (.015, .045, .075) for y in (.015, .045, .075)})
        for region in inserts:
            self.assertEqual(region.conductivity, 400)
            self.assertEqual(region.source, 0)
            self.assertAlmostEqual(region.box[2]-region.box[0], .015)
            self.assertAlmostEqual(region.box[3]-region.box[1], .015)
        self.assertEqual(sanity_check(dsl).issues, [])

    def test_screening_keeps_physics_mesh_and_acceptance_fixed(self):
        frozen = signature(initial_dsl(), exclude_solver=True)
        for _, method, iterations, tolerance in VARIANTS:
            candidate = variant_dsl(method, iterations, tolerance)
            self.assertEqual(signature(candidate, exclude_solver=True), frozen)
            self.assertLessEqual(candidate.numerics.solver.tol, 1e-8)
            self.assertLessEqual(iterations, POLICY.max_iterations)
        self.assertEqual(POLICY.relative_residual, 1e-8)

    def test_internal_convergence_does_not_override_true_residual(self):
        diag = {"converged": True, "nonfinite_nodes": 0, "T_min": 20., "T_max": 100.,
                "T_mean": 58.9, "true_residual_l2": 2.4e-5, "rhs_l2": 100.,
                "residual_norm": "l2_unpreconditioned_eliminated_system"}
        report = RunReport(True, "done", True, "", 0, False, "", "", diag)
        self.assertFalse(evidence_for(report, initial_dsl(), POLICY)["algebraic_acceptance"])
        diag["true_residual_l2"] = 2.6e-7
        self.assertTrue(evidence_for(report, initial_dsl(), POLICY)["algebraic_acceptance"])

    def test_field_gate_uses_relative_error(self):
        with patch("scripts.verify_case114.score", return_value=SimpleNamespace(
                rel_max=.004, max=.32, rms=.1, span=80.)):
            result = field_error(None, None)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["relative_max"], result["max_K"]/result["span_K"])

    def test_vtk_xyz_coordinates_are_probed_as_2d(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "case114").mkdir()
            (folder / "case114/frame.vtu").write_text('<VTKFile><DataArray format="ascii"/></VTKFile>')
            frame = SimpleNamespace(points=np.array([[0., .02, 0.], [.1, .03, 0.]]))
            with patch("scripts.verify_case114.discover_frames", return_value=["frame"]), \
                 patch("scripts.verify_case114.read_frame", return_value=frame), \
                 patch("scripts.verify_case114.scalar_values", return_value=([100., 20.], "point")), \
                 patch("scripts.verify_case114.probe_field", return_value=[100., 20.]) as probe:
                self.assertTrue(check_export(folder)["passed"])
            self.assertEqual(probe.call_args.args[2], [[0., .02], [.1, .03]])


if __name__ == "__main__":
    unittest.main()
