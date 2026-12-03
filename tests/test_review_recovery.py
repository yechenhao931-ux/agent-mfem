"""Evidence, rollback, retry and budget regressions, including real MFEM solves."""
import asyncio
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem.agent.diagnoser import _describe as describe_diagnosis
from agent_mfem.agent.dsl_fixer import _describe as describe_repair
from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.flow import pipeline
from agent_mfem.diagnose import diagnose, numerical_context, phys_check
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.result_review import ReviewDecision, ReviewPolicy, run_result_review, signature
from agent_mfem.runner import RunReport, is_built, mfem_dir
from scripts.verify_case114 import initial_dsl as case114
from scripts.verify_case115 import initial_dsl as case115


def report(residual=1., converged=True):
    return RunReport(True, "done", True, "", 0, False, "", "", {
        "converged": converged, "iterations": 1000, "nonfinite_nodes": 0,
        "T_min": 20., "T_max": 100., "T_mean": 50., "ndofs": 3609,
        "true_residual_l2": residual, "rhs_l2": 100.,
        "residual_norm": "l2_unpreconditioned_eliminated_system"})


def decision(solver=None):
    return ReviewDecision(action="repair_solver" if solver else "accept", solver=solver,
                          reason="controlled test decision", evidence_ids=["E_residual"],
                          expected_effect="reduce residual" if solver else "finish")


class NumericalEvidenceTests(unittest.TestCase):
    def test_mesh_evidence_is_nominal_and_reaches_both_agents(self):
        dsl, run = case115(), report(converged=False)
        context = numerical_context(run, dsl)
        self.assertAlmostEqual(context["mesh"]["nominal_aspect_ratio"], 200)
        self.assertEqual(context["mesh"]["resolution"], [400, 8])
        self.assertEqual(context["mesh"]["dofs"], 3609)
        self.assertEqual(context["mesh"]["actual_element_quality"], "not_measured")
        self.assertTrue(context["solver"]["iteration_limit_reached"])
        dg = diagnose(run, dsl, phys_check(run.diag, dsl))
        dg.attempt_history = [{"failed_trial": "gmres", "residual": .1}]
        for prompt in (describe_diagnosis(run, dsl, dg, None), describe_repair(dsl, dg)):
            self.assertIn("nominal_aspect_ratio", prompt)
            self.assertIn("failed_trial", prompt)
        other = numerical_context(report(), case114())
        self.assertEqual(other["mesh"]["spacing_basis"], "density_hint_only")


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_flow_restores_selected_artifacts_and_shares_budget_across_cycles(self):
        actions = iter([decision({"max_iter": 5000}), ReviewDecision(
            action="stop", reason="no more ideas", evidence_ids=["E_residual"], expected_effect="stop")])
        async def reviewer(*args):
            return next(actions)
        def failed_candidate(dsl, folder, **kwargs):
            (folder / "case115.gf").write_text("worse field")
            return report(2)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("agent_mfem.result_review.llm_review", side_effect=reviewer) as model, \
                patch("agent_mfem.result_review.probe_dsl", side_effect=failed_candidate) as run:
            work = Path(tmp)
            (work / "case115.gf").write_text("original field")
            state = {"dsl": case115(), "report": report(), "workdir": work,
                     "trace": [], "result_review_policy": ReviewPolicy(max_review_calls=2),
                     "accuracy_policy": AccuracyPolicy(enabled=False), "llm": object()}
            await pipeline._result_review(state)
            self.assertEqual(state["dsl"].numerics.solver.max_iter, 1000)
            self.assertEqual((work / "case115.gf").read_text(), "original field")
            self.assertEqual((work / "result_review/cycle_00/solve_01/case115.gf").read_text(), "worse field")
            await pipeline._result_review(state)
            self.assertEqual(state["result_review_calls"], 2)
            self.assertEqual(state["result_review_repairs"], 1)
            self.assertEqual(state["result_review_stop_reason"], "result_review_review_call_budget_exhausted")
            self.assertEqual(model.call_count, 2)
            self.assertEqual(run.call_count, 1)

    async def test_worse_candidate_rolls_back_then_new_patch_succeeds(self):
        calls = []
        async def reviewer(dsl, evidence, history, policy):
            calls.append((dsl.model_copy(deep=True), copy.deepcopy(evidence), copy.deepcopy(history)))
            if len(calls) == 1:
                return decision({"max_iter": 5000})
            if len(calls) == 2:
                self.assertEqual(dsl.numerics.solver.max_iter, 1000)
                self.assertEqual(evidence["E_attempt"]["rollback_to"], 0)
                failed = [h for h in history if h.get("kind") == "attempt"][-1]
                self.assertEqual(failed["solver"]["max_iter"], 5000)
                self.assertEqual(failed["evidence"]["E_residual"]["relative"], .02)
                return decision({"tol": 1e-10})
            return decision()
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl",
                side_effect=[report(), report(2), report(1e-10)]) as run:
            work = Path(tmp)/"review"
            result = await run_result_review(case115(), work, reviewer=reviewer)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(json.loads((work/"solve_01/dsl.json").read_text())["numerics"]["solver"]["max_iter"], 5000)
            self.assertEqual(json.loads((work/"solve_02/dsl.json").read_text())["numerics"]["solver"]["max_iter"], 1000)
        self.assertEqual((result["status"], result["repairs"], result["review_calls"]), ("accepted", 2, 3))
        self.assertEqual(result["selected_round"], 2)
        self.assertEqual(result["rollbacks"], 1)

    async def test_duplicate_proposal_is_reprompted_without_solver_execution(self):
        count = 0
        async def reviewer(dsl, evidence, history, policy):
            nonlocal count
            count += 1
            if count <= 2:
                return decision({"max_iter": 5000})
            if count == 3:
                self.assertIn("repeated", evidence["E_proposal_rejected"]["error"])
                self.assertEqual(evidence["E_budget"]["repairs_remaining"], policy.max_repairs - 1)
                return decision({"tol": 1e-10})
            return decision()
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl",
                side_effect=[report(), report(2), report(1e-10)]) as run:
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["review_calls"], 4)
        self.assertEqual(result["decisions"][1]["status"], "proposal_rejected")

    async def test_repeated_invalid_proposals_exhaust_only_review_budget(self):
        async def reviewer(*args):
            return decision({"max_iter": 100000})
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report()) as run:
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer,
                                             policy=ReviewPolicy(max_review_calls=3))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["repairs"], 0)
        self.assertEqual(result["review_calls"], 3)
        self.assertEqual(result["reason"], "review_call_budget_exhausted")
        self.assertEqual(result["selected_round"], 0)

    async def test_timeout_and_zero_call_budget_are_bounded(self):
        async def slow(*args):
            await asyncio.sleep(1)
            return decision()
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report()):
            result = await run_result_review(case115(), Path(tmp)/"slow", reviewer=slow,
                                             policy=ReviewPolicy(review_timeout=.01))
            zero = await run_result_review(case115(), Path(tmp)/"zero", reviewer=slow,
                                           policy=ReviewPolicy(max_review_calls=0))
        self.assertEqual(result["reason"], "review_timeout")
        self.assertEqual(result["review_calls"], 1)
        self.assertEqual(zero["review_calls"], 0)

    async def test_nonfinite_or_crashed_trial_is_retained_and_recoverable(self):
        nonfinite = report(2)
        nonfinite.diag.update(T_mean=float("nan"), nonfinite_nodes=1)
        crash = RunReport(False, "run", True, "", 1, False, "", "solver crashed", None)
        for failed in (nonfinite, crash, RuntimeError("mesh builder failed")):
            actions = iter([decision({"max_iter": 5000}), decision({"tol": 1e-10}), decision()])
            async def reviewer(*args):
                return next(actions)
            with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl",
                    side_effect=[report(), failed, report(1e-10)]):
                work = Path(tmp)/"r"
                result = await run_result_review(case115(), work, reviewer=reviewer)
                saved = json.loads((work/"solve_01/run_report.json").read_text())
                self.assertNotIn("NaN", json.dumps(saved))
            self.assertEqual(result["status"], "accepted")
            self.assertEqual(result["rounds"][1]["outcome"], "candidate_invalid")

    async def test_contract_pass_beats_unconverged_smaller_residual(self):
        actions = iter([decision({"max_iter": 5000}), decision()])
        async def reviewer(*args):
            return next(actions)
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl",
                side_effect=[report(1e-12, False), report(1e-10, True)]):
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer)
        self.assertEqual(result["accepted_round"], 1)

    async def test_previous_cycle_signature_prevents_resolve(self):
        trial = case115().model_copy(deep=True)
        trial.numerics.solver.max_iter = 5000
        async def reviewer(*args):
            return decision({"max_iter": 5000})
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report()) as run:
            result = await run_result_review(case115(), Path(tmp)/"r", reviewer=reviewer,
                prior_history=[{"kind": "attempt", "signature": signature(trial)}],
                policy=ReviewPolicy(max_review_calls=2))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["repairs"], 0)


@unittest.skipUnless(is_built(mfem_dir()) and (Path(gmsh_bin()).is_file() or shutil.which(gmsh_bin())),
                     "MFEM and Gmsh required")
class RealRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_case114_real_failure_rollback_and_recovery(self):
        actions = iter([decision({"max_iter": 5000}), decision({"type": "gmres"}),
                        decision({"tol": 1e-10}), decision()])
        async def reviewer(dsl, evidence, history, policy):
            if evidence["E_attempt"]["last_round"] == 2:
                self.assertEqual(dsl.numerics.solver.type, "cg")
                self.assertEqual(evidence["E_attempt"]["rollback_to"], 1)
                self.assertEqual(history[-1]["solver"]["type"], "gmres")
            return next(actions)
        with tempfile.TemporaryDirectory(prefix="review_recovery_") as tmp:
            work = Path(tmp)/"r"
            result = await run_result_review(case114(), work, reviewer=reviewer,
                                             policy=ReviewPolicy(max_repairs=3), name="solver")
            self.assertTrue((work/"solve_02/case114.gf").is_file())
            self.assertTrue((work/"solve_03/case114.gf").is_file())
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["accepted_round"], 3)
        self.assertEqual(result["rollbacks"], 1)
        self.assertEqual(result["review_calls"], 4)
        self.assertTrue(all(row["problem_preserved"] for row in result["rounds"]))
