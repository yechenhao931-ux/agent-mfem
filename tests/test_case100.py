"""The case100 oracle must reject wrong physics, not harmless serialization choices."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agent_mfem.dsl import HeatDSL
from scripts.check_case100 import HOLES, grade, sample

ROOT = Path(__file__).resolve().parent.parent


def _raw():
    return json.loads((ROOT / "examples" / "transient_heat_multi_through_holes_3d.json").read_text())


class Case100ContractTest(unittest.TestCase):
    def test_center_width_and_unit_conversions_match_case9(self):
        derived = []
        for x_mm, y_mm in [(50, 35), (100, 70), (150, 40)]:
            x, y = x_mm / 1000, y_mm / 1000
            dx, dy = 20 / 1000 / 2, 3 / 100 / 2
            derived.append([x - dx, y - dy, 0, x + dx, y + dy, 2 / 100])
        for actual, expected in zip(derived, HOLES):
            for a, e in zip(actual, expected):
                self.assertAlmostEqual(a, e)
        self.assertAlmostEqual(0.05 * 1000, 50)
        self.assertAlmostEqual(7.85 * 0.001 / 0.01**3, 7850)
        self.assertAlmostEqual(0.46 / 0.001, 460)
        self.assertEqual(3 * 60 + 20, 200)
        self.assertEqual(1000 / 1000, 1)

    def test_correct_raw_and_normalized_dsl_pass_without_mutation(self):
        raw = _raw()
        before = copy.deepcopy(raw)
        self.assertTrue(grade(raw)["passed"])
        self.assertEqual(raw, before)
        self.assertTrue(grade(HeatDSL.from_dict(raw).normalized())["passed"])

    def test_names_order_and_unpinned_solver_are_not_errors(self):
        raw = _raw()
        raw["domain"]["voids"].reverse()
        for i, hole in enumerate(raw["domain"]["voids"]):
            hole["name"] = f"opening{i}"
        raw["numerics"]["solver"] = {"type": "gmres", "preconditioner": "none", "max_iter": 4000}
        raw["output"]["name"] = "arbitrary"
        raw["domain"]["mesh"]["msh_file"] = "another.msh"
        self.assertTrue(grade(raw)["passed"])

    def test_valid_but_wrong_physics_is_rejected(self):
        for fault in ("missing_hole", "sealed_hole", "shifted_hole", "width_as_half_width",
                      "conductivity", "density", "specific_heat", "swapped_walls",
                      "wrong_time", "steady", "initial_temperature", "heat_source"):
            raw = _raw()
            if fault == "missing_hole":
                raw["domain"]["voids"].pop()
            elif fault == "sealed_hole":
                raw["domain"]["voids"][0]["min"][2] = 0.005
                raw["domain"]["voids"][0]["max"][2] = 0.015
            elif fault == "shifted_hole":
                for key in ("min", "max"):
                    raw["domain"]["voids"][1][key][1] -= 0.01
            elif fault == "width_as_half_width":
                raw["domain"]["voids"][0]["min"][0] -= 0.01
                raw["domain"]["voids"][0]["max"][0] += 0.01
            elif fault in ("conductivity", "density", "specific_heat"):
                raw["physics"]["material"][fault] /= 1000
            elif fault == "swapped_walls":
                raw["physics"]["boundary"]["left"]["temperature"] = 20
                raw["physics"]["boundary"]["right"]["temperature"] = 100
            elif fault == "wrong_time":
                raw["numerics"]["time"]["t_end"] = 3.2
            elif fault == "steady":
                raw["problem"]["type"] = "steady_heat"
                raw["numerics"].pop("time")
            elif fault == "initial_temperature":
                raw["physics"]["initial_temperature"] = 100
            else:
                raw["physics"]["source"]["value"] = 1000
            with self.subTest(fault=fault):
                result = grade(raw)
                self.assertTrue(result["schema_valid"], result)
                self.assertFalse(result["physics_passed"], result)
                self.assertFalse(result["passed"], result)

    def test_discretization_and_output_errors_are_separate_from_physics(self):
        for fault in ("time_step", "mesh", "order", "output"):
            raw = _raw()
            if fault == "time_step":
                raw["numerics"]["time"]["dt"] = 0.5
                raw["output"]["save_every"] = 20
            elif fault == "mesh":
                raw["domain"]["mesh"]["resolution"] = [20, 10, 2]
            elif fault == "order":
                raw["numerics"]["fem"]["order"] = 2
            else:
                raw["output"]["save_every"] = 1
            with self.subTest(fault=fault):
                result = grade(raw)
                self.assertTrue(result["physics_passed"], result)
                self.assertFalse(result["passed"], result)

    def test_invalid_schema_is_not_a_success(self):
        raw = _raw()
        raw["physics"]["material"]["density"] = -1
        self.assertFalse(grade(raw)["schema_valid"])
        self.assertFalse(grade({})["passed"])


class Case100SamplingTest(unittest.IsolatedAsyncioTestCase):
    async def _sample(self, parser, repeats):
        with tempfile.TemporaryDirectory(prefix="case100_sampling_") as temp:
            root = Path(temp)
            case = root / "case" / "case100"
            case.mkdir(parents=True)
            prompt = "Only this NL, never the gold contract."
            (case / "prompt.txt").write_text(prompt)
            output = io.StringIO()
            with patch("scripts.check_case100.ROOT", root), \
                 patch("agent_mfem.agent.intent_parser.parse_intent", parser), \
                 patch("agent_mfem.llm.LLMClient") as client, redirect_stdout(output):
                client.return_value.model = "mock-model"
                client.return_value.temperature = 1.0
                args = SimpleNamespace(repeats=repeats, temperature=1.0, timeout=1)
                status = await sample(args)
            summary, = (root / "workspace" / "case100_parse").glob("*/summary.json")
            records = json.loads(summary.read_text())
            snapshots = [json.loads(p.read_text()) for p in sorted(summary.parent.glob("run*/parsed.json"))]
            for call in parser.call_args_list:
                self.assertEqual(call.args[1], prompt)
                self.assertEqual(set(call.kwargs), {"ask_user"})
            return status, records, snapshots, output.getvalue()

    async def test_first_parsed_dsl_is_frozen_including_wrong_semantics(self):
        correct = HeatDSL.from_dict(_raw())
        wrong_raw = _raw()
        wrong_raw["numerics"]["time"]["t_end"] = 3.2
        wrong = HeatDSL.from_dict(wrong_raw)
        parser = AsyncMock(side_effect=[SimpleNamespace(dsl=d, rounds=3, assumptions=[])
                                        for d in (correct, wrong)])
        status, records, snapshots, output = await self._sample(parser, 2)
        self.assertEqual(status, 1)
        self.assertEqual([r["passed"] for r in records], [True, False])
        self.assertEqual([r["checkpoint"] for r in records], ["post_parse_pre_sanity"] * 2)
        self.assertEqual(snapshots[1]["numerics"]["time"]["t_end"], 3.2)
        self.assertIn("1/2", output)

    async def test_questions_and_api_errors_are_not_semantic_failure_observations(self):
        async def question_then_error(llm, prompt, *, ask_user):
            if parser.await_count == 1:
                ask_user(["What is the density?"])
            raise RuntimeError("simulated API outage")

        parser = AsyncMock(side_effect=question_then_error)
        status, records, snapshots, output = await self._sample(parser, 2)
        self.assertEqual(status, 1)
        self.assertEqual([r["status"] for r in records], ["unexpected_question", "parse_or_api_error"])
        self.assertEqual(records[0]["questions"], ["What is the density?"])
        self.assertEqual(snapshots, [])
        self.assertIn("N/A (no parsed DSL)", output)


if __name__ == "__main__":
    unittest.main()
