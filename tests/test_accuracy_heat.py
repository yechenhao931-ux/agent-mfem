"""General heat ZZ regression: real MFEM/Gmsh, no remote LLM or reference GF."""
import asyncio
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agent_mfem.accuracy import AccuracyPolicy, assess, allowed_candidates, constrain_policy
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.runner import probe_dsl, is_built, mfem_dir
from agent_mfem.flow.pipeline import run_repair_loop, run_from_intent
from test_accuracy import ScriptedLLM, case1, report

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT / "examples" / f"{name}.json").read_text())


def transient():
    raw = example("transient_heat_2d")
    raw["domain"]["mesh"]["resolution"] = [8, 8]
    raw["numerics"]["time"] = {"dt": .01, "t_end": .04}
    raw["output"]["save_every"] = 4
    return HeatDSL.from_dict(raw)


def transient_diag(ratio=.1):
    sample = {"status": "ok", "error_estimate": ratio, "energy_norm": 1}
    return {"converged": True, "zz": {"status": "ok", "sampling": "all_solved_steps",
            "sample_count": 4, "invalid_samples": 0, "temporal_error_assessed": False,
            "worst_time": .01, "worst_sample": sample,
            "final_sample": {**sample, "error_estimate": ratio / 2}}}


class GeneralHeatModelTests(unittest.TestCase):
    def test_locked_nl_flow_keeps_evidence_and_does_not_request_accuracy_patch(self):
        llm = ScriptedLLM([])
        parsed = SimpleNamespace(dsl=case1(), assumptions=[], rounds=1)
        with tempfile.TemporaryDirectory() as temp, \
                patch("agent_mfem.flow.pipeline.parse_intent", new=AsyncMock(return_value=parsed)), \
                patch("agent_mfem.flow.pipeline.runner.probe_dsl", return_value=report()):
            state = asyncio.run(run_from_intent("采用一阶有限元，不允许加密。", llm, temp, enable_sanity=False))
        self.assertEqual(state["halt_reason"], "accuracy_actions_locked_by_requirement")
        self.assertEqual(state["accuracy"].status, "needs_refinement")
        self.assertEqual(state["dsl"].normalized(), case1().normalized())
        self.assertEqual(llm.requests, [])

    def test_transient_uses_worst_step_not_final_step_and_does_not_certify_time(self):
        diag = transient_diag(.03)
        result = assess(transient(), diag, AccuracyPolicy())
        self.assertEqual(result.status, "needs_refinement")
        self.assertEqual(result.relative_indicator, .03)
        self.assertEqual(result.temporal_status, "not_assessed")
        self.assertEqual(result.sample_count, 4)
        for key, value in (("sample_count", 1), ("sample_count", True),
                           ("invalid_samples", 1), ("worst_time", float("nan")),
                           ("temporal_error_assessed", True), ("worst_sample", {}),
                           ("sampling", "final_only"), ("final_sample", {})):
            bad = copy.deepcopy(diag)
            bad["zz"][key] = value
            self.assertEqual(assess(transient(), bad, AccuracyPolicy()).status, "unavailable", key)

    def test_case_constraints_freeze_order_and_grid_independently(self):
        expected = {1: (True, True), 8: (False, True), 9: (False, False),
                    100: (False, False), 101: (False, False), 102: (True, True),
                    113: (True, True), 116: (True, True), 119: (True, True)}
        for case, flags in expected.items():
            prompt = (ROOT / f"case/case{case}/prompt.txt").read_text()
            policy = constrain_policy(AccuracyPolicy(), prompt)
            self.assertEqual((policy.allow_order_increase, policy.allow_mesh_refinement), flags, case)
        frozen = AccuracyPolicy(allow_order_increase=False, allow_mesh_refinement=False)
        self.assertEqual(allowed_candidates(transient(), 81, frozen), [])
        policy = constrain_policy(frozen, "可以升阶，可以加密")
        self.assertEqual(policy, frozen)
        policy = constrain_policy(AccuracyPolicy(), "使用一阶有限元，不允许加密。")
        self.assertFalse(policy.allow_mesh_refinement)
        self.assertFalse(policy.allow_order_increase)

    def test_permission_can_follow_long_unchanged_physics_condition(self):
        prompt = (ROOT / "case/case116/prompt.txt").read_text()
        policy = constrain_policy(AccuracyPolicy(), prompt)
        self.assertTrue(policy.allow_order_increase)
        self.assertTrue(policy.allow_mesh_refinement)
        for text in (
            "采用一阶有限元和初始网格 [40,20]，允许在保持几何、材料、边界条件不变的前提下加密、升阶。",
            "网格和阶次由你选择，允许加密和升阶，但不得改变几何和材料。",
            "不允许改变几何和材料，可以加密、升阶。",
            "固定终止时间并允许网格加密和升阶。",
            "固定时间步长为0.1秒并允许升阶和加密网格。",
            "固定阶跃边界条件并允许网格加密、升阶。",
        ):
            with self.subTest(text=text):
                policy = constrain_policy(AccuracyPolicy(), text)
                self.assertEqual((policy.allow_order_increase, policy.allow_mesh_refinement), (True, True))

    def test_explicit_action_denials_override_permissions_without_crossing_new_directive(self):
        examples = {
            "允许加密、升阶，但禁止加密。": (True, False),
            "禁止加密，但允许升阶。": (True, False),
            "可以升阶但不加密。": (True, False),
            "允许加密但不得升阶。": (False, True),
            "不允许加密、升阶。": (False, False),
            "不可升阶和加密。": (False, False),
            "不额外做均匀加密，允许升阶。": (True, False),
            "允许在保持物理条件不变的前提下加密、升阶，但不允许加密。": (True, False),
            "no mesh refinement; allow order increase": (True, False),
            "allow refinement and order increase; never order increase": (False, True),
            "允许加密和升阶，但升阶不允许。": (False, True),
            "允许加密和升阶，但加密、升阶均不允许。": (False, False),
        }
        for text, flags in examples.items():
            with self.subTest(text=text):
                policy = constrain_policy(AccuracyPolicy(), text)
                self.assertEqual((policy.allow_order_increase, policy.allow_mesh_refinement), flags)

    def test_explicit_field_locks_remain_conservative_on_conflicting_permissions(self):
        for text, flags in (
            ("网格保持不变，但允许加密，允许升阶。", (True, False)),
            ("固定有限元阶数为一阶，但允许升阶和加密。", (False, True)),
            ("不得改变网格和有限元阶数，但允许加密、升阶。", (False, False)),
            ("固定一阶有限元，但允许加密、升阶。", (False, True)),
            ("允许加密、升阶，但保持网格和阶数不变。", (False, False)),
            ("网格不得修改，但允许加密和升阶。", (True, False)),
            ("网格固定为[40,20]，但允许加密和升阶。", (True, False)),
        ):
            with self.subTest(text=text):
                policy = constrain_policy(AccuracyPolicy(), text)
                self.assertEqual((policy.allow_order_increase, policy.allow_mesh_refinement), flags)

    def test_case116_permission_reaches_accuracy_patch_in_NL_flow(self):
        llm = ScriptedLLM([[('numerics.fem.order', 2)]])
        parsed = SimpleNamespace(dsl=case1(), assumptions=[], rounds=1)
        prompt = (ROOT / "case/case116/prompt.txt").read_text()
        with tempfile.TemporaryDirectory() as temp, \
                patch("agent_mfem.flow.pipeline.parse_intent", new=AsyncMock(return_value=parsed)), \
                patch("agent_mfem.flow.pipeline.runner.probe_dsl", side_effect=[report(.03), report(.01)]) as solver:
            state = asyncio.run(run_from_intent(prompt, llm, temp, enable_sanity=False))
        self.assertEqual(state["status"], "done", state["trace"])
        self.assertEqual(state["accuracy_attempts"], 1)
        self.assertEqual(solver.call_count, 2)
        self.assertEqual(state["dsl"].numerics.fem.order, 2)

    def test_every_example_renders_with_zz_and_legacy_path_remains_opt_in(self):
        for path in (ROOT / "examples").glob("*.json"):
            dsl = HeatDSL.from_dict(json.loads(path.read_text()))
            code = render(dsl, estimate_error=True, max_dofs=200000).code
            self.assertIn("zz.SetFluxAveraging(1)", code, path.name)
            self.assertIn("fespace.GetTrueVSize() > 200000", code, path.name)
            self.assertNotIn("ZienkiewiczZhuEstimator", render(dsl).code, path.name)


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class GeneralHeatIntegrationTests(unittest.TestCase):
    def test_transient_every_step_is_recomputed_and_saved_even_between_output_frames(self):
        dsl = transient()
        with tempfile.TemporaryDirectory() as temp:
            rep = probe_dsl(dsl, temp, estimate_error=True, timeout=120)
            self.assertTrue(rep.ok, rep.compile_log + rep.stderr)
            samples = [json.loads(s) for s in (Path(temp) / "zz_samples.jsonl").read_text().splitlines()]
        self.assertEqual(len(samples), 4)
        ratios = [s["zz"]["error_estimate"] / s["zz"]["energy_norm"] for s in samples]
        self.assertGreater(max(ratios) - min(ratios), 1e-6)  # no stale estimator cache
        result = assess(dsl, rep.diag, AccuracyPolicy())
        self.assertAlmostEqual(result.relative_indicator, max(ratios))
        self.assertEqual(result.worst_time, samples[ratios.index(max(ratios))]["time"])
        self.assertEqual(result.temporal_status, "not_assessed")

    def test_transient_llm_candidate_reruns_entire_history_and_reduces_indicator(self):
        dsl = transient()
        llm = ScriptedLLM([[('domain.mesh.refine', 1)]])
        with tempfile.TemporaryDirectory() as temp:
            state = asyncio.run(run_repair_loop(dsl, llm, temp, enable_sanity=False,
                                accuracy_policy=AccuracyPolicy(max_attempts=1), timeout=120))
        history = state["accuracy_history"]
        self.assertEqual(len(history), 2, state["trace"])
        self.assertLess(history[1]["accuracy"]["relative_indicator"], history[0]["accuracy"]["relative_indicator"])
        self.assertEqual([h["accuracy"]["sample_count"] for h in history], [4, 4])
        self.assertEqual(state["dsl"].numerics.time, dsl.numerics.time)

    def test_transient_enforces_actual_dof_ceiling(self):
        with tempfile.TemporaryDirectory() as temp:
            rep = probe_dsl(transient(), temp, estimate_error=True, max_dofs=10, timeout=120)
        self.assertTrue(rep.diag["zz_budget_exceeded"])

    @unittest.skipUnless(shutil.which("gmsh"), "Gmsh unavailable")
    def test_fitted_material_interface_does_not_smooth_real_gradient_jump(self):
        raw = example("steady_heat_multimat_2d")
        raw["domain"]["mesh"]["resolution"] = [8, 8]
        for region in raw["physics"]["regions"]:
            region["source"] = 0
        raw["numerics"]["solver"].update(tol=1e-12, max_iter=3000)
        for transient_mode in (False, True):
            if transient_mode:
                raw["problem"]["type"] = "transient_heat"
                raw["physics"]["initial_temperature"] = 20
                for region in raw["physics"]["regions"]:
                    region.update(density=1, specific_heat=1)
                raw["numerics"]["time"] = {"dt": 1, "t_end": 2}
            dsl = HeatDSL.from_dict(raw)
            with tempfile.TemporaryDirectory() as temp:
                rep = probe_dsl(dsl, temp, estimate_error=True, timeout=120)
            self.assertTrue(rep.ok, rep.compile_log + rep.stderr)
            result = assess(dsl, rep.diag, AccuracyPolicy())
            self.assertNotEqual(result.status, "unavailable", rep.diag)
            if not transient_mode:
                # Piecewise linear exact field: nonzero gradient jump is physical.
                self.assertLess(result.relative_indicator, 1e-6)

    @unittest.skipUnless(shutil.which("gmsh"), "Gmsh unavailable")
    def test_3d_holes_and_moving_slit_have_finite_spatial_evidence(self):
        for name in ("steady_heat_box_through_hole_3d", "transient_heat_slit_multi_through_holes_3d"):
            raw = example(name)
            raw["domain"]["mesh"]["resolution"] = [12, 6, 2]
            if raw["problem"]["type"] == "transient_heat":
                raw["numerics"]["time"] = {"dt": .1, "t_end": .3}
                raw["physics"]["surface_sources"][0]["active_time"] = [0, .15]
            dsl = HeatDSL.from_dict(raw)
            with tempfile.TemporaryDirectory() as temp:
                rep = probe_dsl(dsl, temp, estimate_error=True, timeout=120)
            self.assertTrue(rep.ok, rep.compile_log + rep.stderr)
            self.assertIn(assess(dsl, rep.diag, AccuracyPolicy()).status, ("satisfied", "needs_refinement"), rep.diag)


if __name__ == "__main__":
    unittest.main()
