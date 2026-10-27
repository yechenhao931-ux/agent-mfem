"""Mesh permission, frozen physics, cost and independent spatial acceptance gates."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem.result_review import (ReviewDecision, ReviewPolicy, apply_review_decision,
    constrain_review_policy, run_result_review, signature)
from agent_mfem.spatial_review import verify_spatial
from tests.test_review_recovery import case114, case115, report, decision


def mesh_decision(resolution, **kw):
    return ReviewDecision(action="repair_mesh", mesh_resolution=resolution, reason="mesh redistribution",
                         evidence_ids=["E_discretization"], expected_effect="reduce anisotropy", **kw)


class MeshPolicyTests(unittest.TestCase):
    def test_locked_invalid_unsupported_and_overbudget_mesh_rejected(self):
        dsl = case115()
        policy = ReviewPolicy(allow_mesh_changes=True)
        with self.assertRaises(ValueError):
            apply_review_decision(dsl, mesh_decision([400, 1]), ReviewPolicy())
        for resolution in ([0, 2], [400, 1, 2], [100000, 100000], [400, 8]):
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                apply_review_decision(dsl, mesh_decision(resolution), policy)
        dsl = case114()
        with self.assertRaisesRegex(ValueError, "builtin"):
            apply_review_decision(dsl, mesh_decision([400, 1]), policy)

    def test_only_resolution_and_guarded_solver_can_change(self):
        base = case115()
        policy = ReviewPolicy(allow_mesh_changes=True, max_iterations=5000)
        result = apply_review_decision(base, mesh_decision([400, 1], solver={"max_iter": 5000}), policy)
        self.assertEqual(result.numerics.solver.max_iter, 5000)
        self.assertEqual(signature(base, exclude_solver=True, exclude_resolution=True),
                         signature(result, exclude_solver=True, exclude_resolution=True))
        for params in ({"tol": .1}, {"max_iter": 5001}):
            with self.assertRaises(ValueError):
                apply_review_decision(base, mesh_decision([400, 1], solver=params), policy)
        with self.assertRaises(ValueError):
            mesh_decision([400, 1], physics={})

    def test_natural_language_locks_and_iteration_limit(self):
        policy = ReviewPolicy(allow_mesh_changes=True)
        prompt = Path("case/case115/prompt.txt").read_text()
        constrained = constrain_review_policy(policy, prompt)
        self.assertTrue(constrained.allow_mesh_changes)
        self.assertEqual(constrained.max_iterations, 5000)
        for intent in ("固定网格[400,8]", "允许调整网格，但是不得修改网格", "网格[400,8]"):
            self.assertFalse(constrain_review_policy(policy, intent).allow_mesh_changes)
        self.assertFalse(constrain_review_policy(ReviewPolicy(), prompt).allow_mesh_changes)


class SpatialCheckTests(unittest.TestCase):
    def test_fine_grid_must_converge_before_sampling(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch("agent_mfem.spatial_review.probe_dsl", return_value=report(1)) as run, \
                patch("agent_mfem.spatial_review.probe_field") as sample:
            result = verify_spatial(case115(), Path(tmp), ReviewPolicy(allow_mesh_changes=True))
            fine = run.call_args.args[0]
            self.assertEqual(fine.domain.mesh.resolution, [800, 16])
            self.assertEqual(fine.numerics.solver, case115().numerics.solver)
            sample.assert_not_called()
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "verification_solve_failed_algebraic_contract")

    def test_complete_finite_samples_and_temperature_threshold(self):
        for value, expected in ((20.05, True), (20.2, False), (None, False), (float("nan"), False)):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp, \
                    patch("agent_mfem.spatial_review.probe_dsl", return_value=report(1e-10)), \
                    patch("agent_mfem.spatial_review.probe_field", side_effect=[[20.]*1089, [value]*1089]):
                result = verify_spatial(case115(), Path(tmp), ReviewPolicy(allow_mesh_changes=True))
                self.assertEqual(result["passed"], expected)


class MeshLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_algebraic_pass_with_spatial_failure_cannot_be_accepted(self):
        async def reviewer(*args):
            return decision()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("agent_mfem.result_review.probe_dsl", return_value=report(1e-10)), \
                patch("agent_mfem.spatial_review.verify_spatial", return_value={"passed": False, "status": "unavailable"}):
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer,
                                             policy=ReviewPolicy(allow_mesh_changes=True))
        self.assertEqual(result["status"], "halt")
        self.assertIn("acceptance rejected", result["error"])
        self.assertEqual(result["spatial_checks"], 1)

    async def test_changed_mesh_cannot_win_on_residual_alone(self):
        calls = 0
        async def reviewer(dsl, evidence, history, policy):
            nonlocal calls
            calls += 1
            if calls == 1:
                return mesh_decision([400, 1])
            if calls == 2:
                self.assertEqual(dsl.domain.mesh.resolution, [400, 8])
                self.assertEqual(evidence["E_attempt"]["rollback_to"], 0)
                self.assertFalse(evidence["E_attempt"]["last_spatial"]["passed"])
                return mesh_decision([200, 1])
            return decision()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("agent_mfem.result_review.probe_dsl", side_effect=[report(), report(1e-12), report(1e-10)]), \
                patch("agent_mfem.spatial_review.verify_spatial", side_effect=[
                    {"passed": False, "status": "measured", "max_delta_K": 2.},
                    {"passed": True, "status": "measured", "max_delta_K": .01}]):
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer,
                                             policy=ReviewPolicy(allow_mesh_changes=True))
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["selected_round"], 2)
        self.assertEqual(result["spatial_checks"], 2)
        self.assertTrue(all(r["problem_preserved"] for r in result["rounds"]))

    async def test_zero_spatial_budget_cannot_bypass_verification(self):
        async def reviewer(*args):
            return decision()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("agent_mfem.result_review.probe_dsl", return_value=report(1e-10)), \
                patch("agent_mfem.spatial_review.verify_spatial") as verify:
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer,
                policy=ReviewPolicy(allow_mesh_changes=True, max_spatial_checks=0))
        verify.assert_not_called()
        self.assertEqual(result["status"], "halt")
        self.assertEqual(result["reason"], "spatial_check_budget_exhausted")


if __name__ == "__main__":
    unittest.main()
