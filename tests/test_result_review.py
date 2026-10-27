"""The reviewer cannot turn a completed but inaccurate solve into a pass."""
import asyncio
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from agent_mfem.dsl import HeatDSL
from agent_mfem.llm.messages import assistant, ToolCall
from agent_mfem.result_review import (
    ReviewDecision, ReviewPolicy, apply_solver_decision, evidence_for,
    llm_review, run_result_review, signature,
)
from agent_mfem.runner import RunReport
from scripts.run_case112_result_review import initial_dsl, rule_review


def report(residual=1.0, rhs=100.0):
    return RunReport(True, "done", True, "", 0, False, "", "", {
        "converged": True, "iterations": 29, "nonfinite_nodes": 0,
        "T_min": 0.0, "T_max": 100.0, "T_mean": 35.0,
        "true_residual_l2": residual, "rhs_l2": rhs,
        "residual_norm": "l2_unpreconditioned_eliminated_system", "ndofs": 2145,
    })


class EvidenceTests(unittest.TestCase):
    def test_converged_and_in_bounds_does_not_imply_acceptable(self):
        e = evidence_for(report(), initial_dsl(), ReviewPolicy())
        self.assertTrue(e["E_field"]["basic_physical_check"]["ok"])
        self.assertFalse(e["algebraic_acceptance"])
        self.assertEqual(e["E_residual"]["relative"], 0.01)

    def test_missing_nonfinite_wrong_norm_and_failed_execution_cannot_pass(self):
        good = report(1e-10)
        self.assertTrue(evidence_for(good, initial_dsl(), ReviewPolicy())["algebraic_acceptance"])
        for key, value in (("true_residual_l2", None), ("true_residual_l2", float("nan")),
                           ("rhs_l2", float("inf")), ("rhs_l2", -1.0),
                           ("residual_norm", "preconditioned"), ("T_mean", None)):
            with self.subTest(key=key, value=value):
                bad = copy.deepcopy(good)
                bad.diag[key] = value
                self.assertFalse(evidence_for(bad, initial_dsl(), ReviewPolicy())["algebraic_acceptance"])
        good.ok = False
        self.assertFalse(evidence_for(good, initial_dsl(), ReviewPolicy())["algebraic_acceptance"])

    def test_zero_rhs_uses_absolute_threshold(self):
        policy = ReviewPolicy(absolute_residual=1e-10)
        for residual, passed in ((1e-11, True), (1e-8, False)):
            e = evidence_for(report(residual, 0), initial_dsl(), policy)
            self.assertIsNone(e["E_residual"]["relative"])
            self.assertEqual(e["algebraic_acceptance"], passed)

    def test_physics_mesh_looser_tolerance_and_budget_escape_rejected(self):
        base = {"action": "repair_solver", "reason": "review", "evidence_ids": ["E_residual"],
                "expected_effect": "reduce residual"}
        for params in ({"physics": {}}, {"mesh": {}}, {"preconditioner": "hypre"}):
            with self.assertRaises(ValidationError):
                ReviewDecision(**base, solver=params)
        for params in ({"tol": .1}, {"max_iter": 10001}, {"type": "cg"}):
            with self.assertRaises(ValueError):
                apply_solver_decision(initial_dsl(), ReviewDecision(**base, solver=params), ReviewPolicy())
        candidate = apply_solver_decision(initial_dsl(), ReviewDecision(**base, solver={"tol": 1e-11}), ReviewPolicy())
        self.assertEqual(signature(candidate, exclude_solver=True), signature(initial_dsl(), exclude_solver=True))
        with self.assertRaises(ValidationError):
            ReviewPolicy(relative_residual=float("inf"))


class ReviewLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_existing_first_solve_is_reused_and_confirmation_is_respected(self):
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report(1e-10)) as run:
            root = Path(tmp)
            original = root/"original"
            original.mkdir()
            (original/"case112.gf").write_text("initial field")
            result = await run_result_review(initial_dsl(), root/"review", reviewer=rule_review,
                                             initial_report=report(), initial_workdir=original,
                                             initial_seconds=1.25)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(result["rounds"][0]["seconds"], 1.25)
            self.assertEqual((root/"review/solve_00/case112.gf").read_text(), "initial field")
            self.assertEqual(result["status"], "accepted")
            run.reset_mock()
            rejected = await run_result_review(initial_dsl(), root/"rejected", reviewer=rule_review,
                                               initial_report=report(), initial_workdir=original,
                                               ask_confirm=lambda *_: False)
            run.assert_not_called()
            self.assertEqual(rejected["repairs"], 0)
            self.assertEqual(rejected["reason"], "user_rejected_patch")

    async def test_model_false_acceptance_is_not_allowed(self):
        async def bad(*args):
            return ReviewDecision(action="accept", reason="looks fine", evidence_ids=["E_solver"],
                                  expected_effect="none")
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report()):
            result = await run_result_review(initial_dsl(), Path(tmp)/"run", reviewer=bad)
        self.assertEqual(result["status"], "halt")
        self.assertIn("acceptance rejected", result["error"])
        self.assertIsNone(result["accepted_round"])

    async def test_bad_candidate_rolls_back_without_overwriting_original(self):
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl",
                                                        side_effect=[report(1), report(2)]) as run:
            root = Path(tmp)/"run"
            result = await run_result_review(initial_dsl(), root, reviewer=rule_review)
            self.assertTrue((root/"solve_00/dsl.json").exists())
            self.assertTrue((root/"solve_01/dsl.json").exists())
            self.assertEqual(run.call_count, 2)  # Repeated rule proposal is never re-executed.
        self.assertEqual(result["reason"], "review_call_budget_exhausted")
        self.assertEqual(result["rounds"][1]["outcome"], "candidate_not_improved")
        self.assertEqual(result["rollback_to"], 0)
        self.assertEqual(result["status"], "halt")

    async def test_zero_repair_budget_does_not_execute_proposal(self):
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report()) as run:
            result = await run_result_review(initial_dsl(), Path(tmp)/"run", reviewer=rule_review,
                                              policy=ReviewPolicy(max_repairs=0))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["repairs"], 0)
        self.assertEqual(result["reason"], "repair_budget_exhausted")

    async def test_healthy_result_has_no_repair(self):
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report(1e-10)):
            result = await run_result_review(initial_dsl(), Path(tmp)/"run", reviewer=rule_review)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["repairs"], 0)

    async def test_model_tool_dispatch_is_validated_and_no_oracle_sent(self):
        class FakeLLM:
            def bind_tools(self, tools):
                self.tools = tools
                return self
            async def invoke(self, messages):
                self.messages = messages
                return assistant(tool_calls=[ToolCall("1", "submit_result_review", {
                    "action": "repair_solver", "reason": "large residual", "evidence_ids": ["E_residual"],
                    "expected_effect": "smaller residual", "solver": {"tol": 1e-11}})])
        fake = FakeLLM()
        dsl, policy = initial_dsl(), ReviewPolicy()
        result = await llm_review(fake, dsl, evidence_for(report(), dsl, policy), [], policy)
        self.assertEqual(result.solver.tol, 1e-11)
        payload = fake.messages[-1].content
        for hidden in ("max_error_K", "100-1000*x", "rms_error", "true_midpoint_C"):
            self.assertNotIn(hidden, payload)


if __name__ == "__main__":
    unittest.main()
