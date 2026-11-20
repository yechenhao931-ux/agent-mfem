"""Reference-free ZZ checks; no credentials, remote model, or reference GF."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from agent_mfem.accuracy import (AccuracyPolicy, allowed_candidates, assess,
                                 select_fixed_candidate, validate_candidate)
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.diagnose import diagnose
from agent_mfem.flow.pipeline import run_repair_loop
from agent_mfem.llm import ToolCall, assistant, to_openai
from agent_mfem.runner import RunReport, is_built, mfem_dir, probe_dsl


def case1(order=1):
    return HeatDSL.from_dict({
        "domain": {"dim": 2, "shape": "rectangle", "size": [.1, .1],
                   "mesh": {"element": "quad", "resolution": [32, 32]}},
        "physics": {"material": {"conductivity": 50}, "source": {"value": 4e6},
                    "boundary": {"left": {"type": "dirichlet", "temperature": 100},
                                 "right": {"type": "dirichlet", "temperature": 20}}},
        "numerics": {"fem": {"order": order}},
    })


def report(relative=.03, **extra):
    diag = {"converged": True, "nonfinite_nodes": 0, "T_min": 20, "T_max": 164,
            "ndofs": 1089, "num_elements": 1024,
            "zz": {"status": "ok", "error_estimate": relative * 100,
                   "energy_norm": 100, "hotspots": []}, **extra}
    return RunReport(True, "done", True, "", 0, False, "", "", diag)


class ScriptedLLM:
    def __init__(self, patches):
        self.patches = iter(patches)
        self.requests = []

    def bind_tools(self, tools):
        return self

    async def invoke(self, messages):
        self.requests.append(copy.deepcopy(to_openai(messages)))
        return assistant(tool_calls=[ToolCall("patch", "patch_dsl", {
            "changes": [{"path": p, "value": v} for p, v in next(self.patches)],
            "rationale": "scripted test decision, not a remote LLM result",
        })])


class AccuracyModelTests(unittest.TestCase):
    def test_policy_validates_and_cannot_be_mutated(self):
        policy = AccuracyPolicy()
        for kwargs in ({"relative_target": 0}, {"relative_target": float("nan")},
                       {"max_dofs": 0}, {"max_attempts": -1}, {"strategy": "unknown"}, {"answer_key": "x"}):
            with self.assertRaises(ValidationError):
                AccuracyPolicy(**kwargs)
        with self.assertRaises(ValidationError):
            policy.relative_target = .5

    def test_indicator_is_not_rms_and_missing_data_is_not_success(self):
        self.assertEqual(assess(case1(), report(.01).diag, AccuracyPolicy()).status, "satisfied")
        self.assertEqual(assess(case1(), report().diag, AccuracyPolicy()).status, "needs_refinement")
        for raw in (None, {}, {"status": "invalid_solution"},
                    {"status": "ok", "error_estimate": float("nan"), "energy_norm": 1},
                    {"status": "ok", "error_estimate": 1, "energy_norm": 0},
                    {"status": "ok", "error_estimate": True, "energy_norm": 1}):
            self.assertEqual(assess(case1(), {"zz": raw}, AccuracyPolicy()).status, "unavailable")
        self.assertEqual(assess(case1(), report(0).diag, AccuracyPolicy()).relative_indicator, 0)
        self.assertEqual(assess(case1(), None, AccuracyPolicy(enabled=False)).status, "disabled")

    def test_only_single_action_monotonic_bounded_patches_are_allowed(self):
        before = case1()
        candidates = allowed_candidates(before, 1089, AccuracyPolicy())
        self.assertEqual(len(candidates), 2)
        self.assertEqual(validate_candidate(before, case1(2), candidates), [])
        for changed in (before, case1(3)):
            self.assertTrue(validate_candidate(before, changed, candidates))
        changed = case1(2)
        changed.physics.material.conductivity = 25
        self.assertTrue(validate_candidate(before, changed, candidates))
        self.assertEqual(allowed_candidates(before, 1089, AccuracyPolicy(max_dofs=2000)), [])
        self.assertEqual([c["path"] for c in allowed_candidates(before, 1089, AccuracyPolicy(max_order=1))],
                         ["domain.mesh.refine"])

    def test_fixed_priorities_fallback_and_empty_candidates(self):
        candidates = allowed_candidates(case1(), 1089, AccuracyPolicy())
        before = copy.deepcopy(candidates)
        for strategy, path in (("p_first", "numerics.fem.order"), ("h_first", "domain.mesh.refine")):
            # Selection does not depend on the generator's list order.
            self.assertEqual(select_fixed_candidate(candidates[::-1], strategy)["path"], path)
            for only in candidates:
                self.assertEqual(select_fixed_candidate([only], strategy), only)
            self.assertIsNone(select_fixed_candidate([], strategy))
        self.assertEqual(candidates, before)
        with self.assertRaises(ValueError):
            select_fixed_candidate(candidates, "llm")

    def test_renderer_is_opt_in_and_has_no_reference_solution(self):
        old = render(case1()).code
        code = render(case1(), estimate_error=True, max_dofs=2000).code
        self.assertNotIn("ZienkiewiczZhuEstimator", old)
        self.assertIn("ZienkiewiczZhuEstimator", code)
        self.assertIn("zz.SetWithCoeff(false)", code)
        self.assertNotIn("ComputeL2Error", code)
        self.assertNotIn("reference.gf", code)
        self.assertIn("fespace.GetTrueVSize() > 2000", code)

    def test_compile_diagnosis_uses_actual_instrumented_line_map(self):
        rendered = render(case1(), estimate_error=True, max_dofs=2000)
        line = rendered.field_map["numerics.fem.order"][0][0]
        failed = RunReport(False, "compile", False, f"probe.cpp:{line}:1: error", None,
                           False, "", "", None, rendered.field_map)
        self.assertIn("numerics.fem.order", diagnose(failed, case1()).suspect_fields)


class AccuracyFlowTests(unittest.TestCase):
    def run_flow(self, reports, llm=None, **kwargs):
        with tempfile.TemporaryDirectory() as temp, \
                patch("agent_mfem.flow.pipeline.runner.probe_dsl", side_effect=reports) as probe:
            state = asyncio.run(run_repair_loop(case1(), llm, temp, enable_sanity=False, **kwargs))
            saved = json.loads((Path(temp) / "accuracy_report.json").read_text())
            return state, saved, probe.call_args_list

    def test_explicit_fixed_strategies_rerun_without_any_llm(self):
        for strategy, path in (("p_first", "numerics.fem.order"), ("h_first", "domain.mesh.refine")):
            with self.subTest(strategy=strategy):
                state, saved, calls = self.run_flow([report(), report(.001)],
                    repair_policy="deterministic_only", accuracy_policy=AccuracyPolicy(strategy=strategy))
                self.assertEqual(state["status"], "done")
                self.assertEqual(state["attempts"], 0)
                self.assertEqual(state["accuracy_attempts"], 1)
                self.assertEqual(state["dsl"].physics, case1().physics)
                self.assertEqual(saved["strategy"], strategy)
                self.assertEqual(saved["numerical_run_count"], 2)
                self.assertEqual(saved["numerical_run_seconds"], sum(h["seconds"] for h in saved["numerical_history"]))
                self.assertEqual(saved["history"][0]["proposal"]["changes"], [[path, 2 if strategy == "p_first" else 1]])
                self.assertEqual(saved["numerical_history"][1]["changes"], saved["history"][0]["proposal"]["changes"])
                self.assertEqual(len(calls), 2)

    def test_explicit_llm_accuracy_is_independent_of_ordinary_repair_policy(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        state, _, _ = self.run_flow([report(), report(.001)], llm,
            repair_policy="deterministic_only", accuracy_policy=AccuracyPolicy(strategy="llm"))
        self.assertEqual(state["status"], "done")
        self.assertEqual(len(llm.requests), 1)
        # Omitting the new strategy preserves old rules-only callers.
        llm = ScriptedLLM([])
        state, _, calls = self.run_flow([report()], llm, repair_policy="deterministic_only")
        self.assertEqual(state["halt_reason"], "accuracy_requires_llm_or_user")
        self.assertEqual(llm.requests, [])
        self.assertEqual(len(calls), 1)

    def test_fixed_strategy_falls_back_and_respects_locks_and_budgets(self):
        state, saved, _ = self.run_flow([report(), report(.001)],
            accuracy_policy=AccuracyPolicy(strategy="p_first", max_order=1))
        self.assertEqual(state["dsl"].numerics.fem.order, 1)
        self.assertEqual(state["dsl"].domain.mesh.refine, 1)
        self.assertEqual(saved["history"][0]["proposal"]["candidates"][0]["path"], "domain.mesh.refine")
        for kwargs, reason in (
            ({"allow_order_increase": False, "allow_mesh_refinement": False}, "accuracy_actions_locked_by_requirement"),
            ({"max_dofs": 2000}, "accuracy_no_action_within_budget"),
            ({"max_attempts": 0}, "accuracy_attempt_budget_exhausted"),
        ):
            state, _, calls = self.run_flow([report()], accuracy_policy=AccuracyPolicy(strategy="p_first", **kwargs))
            self.assertEqual(state["halt_reason"], reason)
            self.assertEqual(len(calls), 1)

    def test_fixed_strategy_keeps_preferring_its_action_on_each_round(self):
        state, saved, calls = self.run_flow([report(.1), report(.05), report(.01)],
            accuracy_policy=AccuracyPolicy(strategy="p_first"))
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["dsl"].numerics.fem.order, 3)
        self.assertEqual(state["dsl"].domain.mesh.refine, 0)
        self.assertEqual(len(calls), 3)
        self.assertEqual([h["proposal"]["strategy"] for h in saved["history"][:-1]], ["p_first", "p_first"])

    def test_fixed_patches_pass_the_same_validator_and_confirmation(self):
        with patch("agent_mfem.flow.pipeline.accuracy_mod.validate_candidate", return_value=["rejected"]):
            state, _, calls = self.run_flow([report()], accuracy_policy=AccuracyPolicy(strategy="p_first"))
        self.assertEqual(state["halt_reason"], "accuracy_repair_failed: accuracy_candidate_rejected")
        self.assertEqual(state["dsl"].normalized(), case1().normalized())
        self.assertEqual(len(calls), 1)
        state, _, calls = self.run_flow([report()], accuracy_policy=AccuracyPolicy(strategy="h_first"),
                                       ask_confirm=lambda *_: False)
        self.assertEqual(state["halt_reason"], "accuracy_user_rejected_patch")
        self.assertEqual(len(calls), 1)

    def test_fixed_strategy_report_mode_never_selects_an_action(self):
        with patch("agent_mfem.flow.pipeline.accuracy_mod.select_fixed_candidate") as select:
            state, _, calls = self.run_flow([report()], accuracy_policy=AccuracyPolicy(mode="report", strategy="h_first"))
        select.assert_not_called()
        self.assertEqual(state["status"], "done")
        self.assertEqual(len(calls), 1)

    def test_llm_gets_evidence_and_patch_is_rerun_without_oracle(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        state, saved, calls = self.run_flow([report(), report(.001)], llm)
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["accuracy_attempts"], 1)
        self.assertEqual(state["attempts"], 0)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0].kwargs["estimate_error"])
        self.assertEqual(state["dsl"].numerics.fem.order, 2)
        self.assertEqual(len(saved["history"]), 2)
        self.assertEqual(saved["history"][0]["dsl"]["numerics"]["fem"]["order"], 1)
        self.assertEqual(saved["history"][1]["dsl"]["numerics"]["fem"]["order"], 2)
        text = str(llm.requests)
        for word in ("spatial_accuracy_insufficient", "candidates", "hotspots", "history"):
            self.assertIn(word, text)
        self.assertNotIn("40000x", text)

    def test_illegal_patches_receive_feedback_before_valid_h_refinement(self):
        llm = ScriptedLLM([
            [("physics.material.conductivity", 1)],
            [("numerics.fem.order", 8)],
            [("numerics.fem.order", 1)],
            [("domain.mesh.refine", 1)],
        ])
        state, _, calls = self.run_flow([report(), report(.01)], llm)
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["dsl"].physics.material.conductivity, 50)
        self.assertEqual(state["dsl"].domain.mesh.refine, 1)
        self.assertEqual(len(llm.requests), 4)
        self.assertEqual(len(calls), 2)

    def test_rejection_preserves_dsl_and_last_solution(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        state, saved, calls = self.run_flow([report()], llm, ask_confirm=lambda *_: False)
        self.assertEqual(state["halt_reason"], "accuracy_user_rejected_patch")
        self.assertEqual(state["dsl"].normalized(), case1().normalized())
        self.assertEqual(len(calls), 1)
        self.assertFalse(saved["history"][0]["proposal"]["accepted"])

    def test_attempt_budget_and_no_llm_are_honest_halts(self):
        state, _, _ = self.run_flow([report()], accuracy_policy=AccuracyPolicy(max_attempts=0))
        self.assertEqual(state["halt_reason"], "accuracy_attempt_budget_exhausted")
        state, _, _ = self.run_flow([report()])
        self.assertEqual(state["halt_reason"], "accuracy_requires_llm_or_user")
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        state, _, calls = self.run_flow([report(), report(.025)], llm,
                                      accuracy_policy=AccuracyPolicy(max_attempts=1))
        self.assertEqual(state["halt_reason"], "accuracy_attempt_budget_exhausted")
        self.assertEqual(len(calls), 2)

    def test_dof_budget_and_missing_estimate_are_not_pass(self):
        state, _, _ = self.run_flow([report()], accuracy_policy=AccuracyPolicy(max_dofs=2000))
        self.assertEqual(state["halt_reason"], "accuracy_no_action_within_budget")
        state, _, _ = self.run_flow([report(zz=None)])
        self.assertEqual(state["halt_reason"], "accuracy_evidence_unavailable")
        state, _, _ = self.run_flow([report(zz_budget_exceeded=True)])
        self.assertEqual(state["halt_reason"], "accuracy_dof_budget_exhausted")

    def test_stagnation_stops_after_two_non_improving_steps(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)], [('numerics.fem.order', 3)]])
        state, _, calls = self.run_flow([report(), report(), report()], llm,
                                      accuracy_policy=AccuracyPolicy(max_attempts=5))
        self.assertEqual(state["halt_reason"], "accuracy_stagnated")
        self.assertEqual(len(calls), 3)

    def test_disabled_check_keeps_legacy_behavior(self):
        state, saved, calls = self.run_flow([report(zz=None)], accuracy_policy=AccuracyPolicy(enabled=False))
        self.assertEqual(state["status"], "done")
        self.assertEqual(saved["result"]["status"], "disabled")
        self.assertFalse(calls[0].kwargs["estimate_error"])

    def test_report_mode_preserves_warning_without_calling_llm_or_mutating_dsl(self):
        for rep, expected in ((report(), "needs_refinement"), (report(zz=None), "unavailable")):
            llm = ScriptedLLM([])
            state, saved, calls = self.run_flow([rep], llm, accuracy_policy=AccuracyPolicy(
                mode="report", allow_order_increase=False, allow_mesh_refinement=False))
            self.assertEqual(state["status"], "done")
            self.assertEqual(state["accuracy"].status, expected)
            self.assertEqual(saved["policy"]["mode"], "report")
            self.assertIn(expected, saved["warning"])
            self.assertEqual(llm.requests, [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(state["dsl"].normalized(), case1().normalized())

    def test_report_mode_does_not_turn_solver_failure_or_dof_stop_into_done(self):
        failed = RunReport(False, "compile", False, "framework error", None, False, "", "", None)
        state, _, _ = self.run_flow([failed], accuracy_policy=AccuracyPolicy(mode="report"))
        self.assertEqual(state["status"], "halt")
        self.assertEqual(state["halt_reason"], "framework_bug (render)")
        state, _, _ = self.run_flow([report(zz_budget_exceeded=True)],
                                    accuracy_policy=AccuracyPolicy(mode="report"))
        self.assertEqual(state["halt_reason"], "accuracy_dof_budget_exhausted")
        state, _, _ = self.run_flow([report(converged=False)], max_attempts=0,
                                    accuracy_policy=AccuracyPolicy(mode="report"))
        self.assertEqual(state["status"], "halt")
        self.assertNotIn("accuracy", state)  # physics gate stops before ZZ advisory

    def test_transient_requires_all_step_evidence_not_a_final_steady_sample(self):
        raw = case1().normalized()
        raw["problem"]["type"] = "transient_heat"
        raw["physics"]["material"].update(density=1000, specific_heat=1000)
        raw["physics"]["initial_temperature"] = 20
        raw["numerics"]["time"] = {"t_end": 1, "dt": .1}
        dsl = HeatDSL.from_dict(raw)
        with tempfile.TemporaryDirectory() as temp, \
                patch("agent_mfem.flow.pipeline.runner.probe_dsl", return_value=report(zz=None)) as probe:
            state = asyncio.run(run_repair_loop(dsl, None, temp, enable_sanity=False))
        self.assertEqual(state["status"], "halt")
        self.assertEqual(state["accuracy"].status, "unavailable")
        self.assertTrue(probe.call_args.kwargs["estimate_error"])
        self.assertIn("zz_samples.jsonl", render(dsl, estimate_error=True).code)

    def test_api_failure_preserves_evidence(self):
        llm = ScriptedLLM([])
        state, saved, calls = self.run_flow([report()], llm)
        self.assertEqual(state["status"], "halt")
        self.assertIn("accuracy_repair_failed", state["halt_reason"])
        self.assertEqual(len(saved["history"]), 1)
        self.assertEqual(len(calls), 1)

    def test_failed_rerun_does_not_reuse_previous_accuracy_result(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        failed = RunReport(False, "compile", False, "framework error", None, False, "", "", None)
        state, saved, _ = self.run_flow([report(), failed], llm)
        self.assertEqual(state["halt_reason"], "framework_bug (render)")
        self.assertIsNone(saved["result"])
        self.assertIsNone(saved["result_dsl_signature"])
        self.assertEqual(saved["latest_run_phase"], "compile")


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class AccuracyIntegrationTests(unittest.TestCase):
    def test_real_report_mode_keeps_solution_with_unmet_zz_target(self):
        with tempfile.TemporaryDirectory() as temp:
            state = asyncio.run(run_repair_loop(case1(), None, temp, enable_sanity=False,
                        accuracy_policy=AccuracyPolicy(mode="report"), dump_solution=True, timeout=120))
            self.assertTrue((Path(temp) / "solution.gf").is_file())
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["accuracy"].status, "needs_refinement")
        self.assertGreater(state["accuracy"].relative_indicator, .02)
        self.assertEqual(state["dsl"].numerics.fem.order, 1)

    def test_real_zz_triggers_p_refinement_and_decreases_without_reference(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        with tempfile.TemporaryDirectory() as temp:
            state = asyncio.run(run_repair_loop(case1(), llm, temp, enable_sanity=False,
                                                 dump_solution=True, timeout=120))
            saved = json.loads((Path(temp) / "accuracy_report.json").read_text())
            self.assertTrue((Path(temp) / "solution.gf").is_file())
        self.assertEqual(state["status"], "done", state["trace"])
        self.assertEqual(state["accuracy_attempts"], 1)
        before, after = [h["accuracy"]["relative_indicator"] for h in saved["history"]]
        self.assertGreater(before, .02)
        self.assertLess(after, .02)
        self.assertLess(after, before / 100)
        self.assertEqual(state["dsl"].physics, case1().physics)

    def test_real_uniform_refinement_also_decreases_indicator(self):
        llm = ScriptedLLM([[('domain.mesh.refine', 1)]])
        with tempfile.TemporaryDirectory() as temp:
            state = asyncio.run(run_repair_loop(case1(), llm, temp, enable_sanity=False, timeout=120))
        self.assertEqual(state["status"], "done", state["trace"])
        self.assertEqual(state["accuracy_attempts"], 1)
        self.assertEqual(state["report"].diag["num_elements"], 4096)
        self.assertLess(state["accuracy"].relative_indicator, .02)

    def test_actual_dof_ceiling_prevents_solve(self):
        with tempfile.TemporaryDirectory() as temp:
            state = asyncio.run(run_repair_loop(case1(), None, temp,
                accuracy_policy=AccuracyPolicy(max_dofs=100), enable_sanity=False))
        self.assertEqual(state["halt_reason"], "accuracy_dof_budget_exhausted")
        self.assertTrue(state["report"].diag["zz_budget_exceeded"])

    def test_3d_linear_field_has_small_indicator(self):
        raw = case1().normalized()
        raw["domain"].update(dim=3, shape="box", size=[.1, .1, .1], origin=[0, 0, 0])
        raw["domain"]["mesh"].update(element="hex", resolution=[4, 4, 4])
        raw["physics"]["source"]["value"] = 0
        dsl = HeatDSL.from_dict(raw)
        with tempfile.TemporaryDirectory() as temp:
            rep = probe_dsl(dsl, temp, estimate_error=True, timeout=120)
        self.assertTrue(rep.ok, rep.compile_log + rep.stderr)
        self.assertEqual(assess(dsl, rep.diag, AccuracyPolicy()).status, "satisfied")


if __name__ == "__main__":
    unittest.main()
