"""User assignments vs adaptive initial values across the actual repair entry points."""
import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem import accuracy, temporal
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import SanityIssue, SanityReport
from agent_mfem.flow import pipeline
from agent_mfem.result_review import ReviewPolicy, constrain_review_policy
from agent_mfem.runner import RunReport
from test_accuracy import ScriptedLLM
from test_temporal_check import fixture

ROOT = Path(__file__).resolve().parents[1]


class ParameterPermissionTests(unittest.TestCase):
    def test_independent_values_and_delegation(self):
        p = accuracy.AccuracyPolicy(temporal_target_k=.03)
        for intent, locks in [
            ("采用四面体网格，时间步和阶数由系统选择", []),
            ("网格 40×20×4、时间步 0.1 s。", ["domain.mesh", "numerics.time.dt"]),
            ("初始网格为 [40,20,4]，dt=0.1 s。", ["numerics.time.dt"]),
            ("采用二阶有限元；以 0.1 s 为时间步。", ["numerics.fem.order", "numerics.time.dt"]),
            ("初始温度20度，网格40×20，固定步长0.1秒但允许减小步长。", ["domain.mesh", "numerics.time.dt"]),
            ("网格[40,20]，允许调整；时间步0.1 s作为初始值。", []),
            ("网格密度40×20，时间步长0.1 s，均为初始值，允许调整。", []),
            ("采用一阶时间积分，内部相对容差1e-8，迭代上限1000。", ["numerics.solver.tol", "numerics.solver.max_iter"]),
            ("固定网格、阶数和时间步。", ["domain.mesh", "numerics.fem.order", "numerics.time.dt"]),
        ]:
            with self.subTest(intent=intent):
                self.assertEqual(accuracy.locked_paths(accuracy.constrain_policy(p, intent)), locks)
        override = p.model_copy(update={"initial_parameters": ("dt",)})
        self.assertTrue(accuracy.constrain_policy(override, "dt=0.1 s").temporal_adapt)
        self.assertFalse(accuracy.constrain_policy(override, "固定dt=0.1 s").temporal_adapt)
        constrained = accuracy.constrain_policy(p, (ROOT / "case/case115/prompt.txt").read_text())
        self.assertFalse(constrained.allow_order_increase)
        self.assertTrue(constrained.allow_max_iter_change)
        self.assertTrue(constrained.allow_mesh_refinement)
        self.assertEqual(accuracy.clarification_text(["时间步长是多少？例如0.2秒"], "0.1"), "时间步长=0.1")

    def test_json_locks_only_supplied_keys_and_detects_parent_changes(self):
        dsl = fixture()
        policy = accuracy.constrain_input_dsl(accuracy.AccuracyPolicy(), {
            "numerics": {"time": {"dt": 1}, "solver": {"tol": 1e-8}}})
        self.assertEqual(accuracy.locked_paths(policy), ["numerics.time.dt", "numerics.solver.tol"])
        modified = dsl.normalized()
        modified["numerics"]["time"]["dt"] /= 2
        self.assertIn("numerics.time.dt", accuracy.validate_parameter_locks(dsl, HeatDSL.from_dict(modified), policy)[0])
        review = constrain_review_policy(ReviewPolicy(allow_mesh_changes=True), "", policy)
        self.assertTrue(review.allow_mesh_changes)
        self.assertFalse(review.allow_solver_tol_change)

    def test_runtime_ladder_skips_user_locked_iteration_budget(self):
        dsl = fixture()
        raw = dsl.normalized()
        raw["numerics"]["solver"].update(max_iter=5, preconditioner="none")
        dsl = HeatDSL.from_dict(raw)
        policy = accuracy.constrain_policy(accuracy.AccuracyPolicy(), "迭代上限为5。")
        dg = pipeline.diag_mod.Diagnosis(phase="run", category="A", klass="not_converged", evidence="",
                                         suspect_fields=["numerics.solver"])
        state = dict(dsl=dsl, dsl_history=[], trace=[], diagnosis=dg, accuracy_policy=policy,
                     repair_policy="deterministic_only", ask_confirm=lambda *_: False)
        asyncio.run(pipeline._repair(state))
        self.assertEqual(state["repair"].changes, [("numerics.solver.preconditioner", "jacobi")])
        asyncio.run(pipeline._confirm(state))
        self.assertEqual(state["dsl"].normalized(), dsl.normalized())

    def test_sanity_keeps_locked_dt_warning_and_still_repairs_free_mesh(self):
        def issue(code, field, value):
            return SanityIssue("warning", code, field, "resolution check", "ratio", 2., "<1",
                               {"field": field, "value": value, "reason": "resolution"})
        issues = [issue("dt_warning", "numerics.time.dt", .5),
                  issue("mesh_warning", "domain.mesh.resolution", [4, 4])]
        state = dict(dsl=fixture(), trace=[], accuracy_policy=accuracy.constrain_policy(
            accuracy.AccuracyPolicy(), "dt=1 秒，请选择网格。"))
        with patch.object(pipeline, "sanity_check", return_value=SanityReport(issues)):
            asyncio.run(pipeline._sanity_check(state))
            asyncio.run(pipeline._sanity_repair(state))
            asyncio.run(pipeline._sanity_confirm(state))
        self.assertEqual(state["dsl"].numerics.time.dt, 1.)
        self.assertEqual(state["dsl"].domain.mesh.resolution, [4, 4])
        self.assertEqual([i.code for i in state["sanity"].issues], ["dt_warning", "mesh_warning"])

    def test_temporal_uses_evidence_and_never_sends_locked_dt_for_repair(self):
        def solve(dsl, *args, **kwargs):
            return RunReport(True, "done", True, "", 0, False, "", "", dict(
                steps=round(2/dsl.numerics.time.dt), ndofs=9, converged=True,
                nonfinite_nodes=0, T_min=0, T_max=0, T_mean=0))
        for text, calls in [("时间步长 1 秒", 0), ("初始时间步长 1 秒", 2)]:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as td:
                p = accuracy.constrain_policy(accuracy.AccuracyPolicy(
                    enabled=False, temporal_target_k=.1, temporal_strategy="llm"), text)
                # The model first requests an untested step; only its corrected proposal can publish.
                llm = ScriptedLLM([[("numerics.time.dt", .25)], [("numerics.time.dt", .5)]])
                first = dict(coarse_dt_s=1, fine_dt_s=.5, field_delta_k=.2, peak_delta_k=0)
                second = dict(coarse_dt_s=.5, fine_dt_s=.25, field_delta_k=.05, peak_delta_k=0)
                with patch("agent_mfem.runner.probe_dsl", side_effect=solve), \
                     patch.object(temporal, "solve_half", side_effect=solve), \
                     patch.object(temporal, "compare", side_effect=[first, second]), patch.object(temporal, "publish"):
                    state = asyncio.run(pipeline.run_repair_loop(fixture(), llm, Path(td), enable_sanity=False,
                                                                accuracy_policy=p))
                self.assertEqual(len(llm.requests), calls)
                self.assertEqual(state["dsl"].numerics.time.dt, .25 if calls else 1.)
                if calls:
                    self.assertIn("field_delta_k", str(llm.requests[0]))
                    self.assertEqual(state["temporal_history"][0]["proposal"]["changes"], [("numerics.time.dt", .5)])
                else:
                    self.assertEqual(state["halt_reason"], "temporal_target_unmet_at_requested_dt")
