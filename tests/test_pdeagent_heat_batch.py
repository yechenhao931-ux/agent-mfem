"""Coverage of the Heat adapter's public inputs, grid order and reference gates."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from agent_mfem.dsl import HeatDSL
from scripts.pdeagent_heat_inputs import heat_dsl, heat_prompt, public_heat_input, select_heat_cases
from scripts.pdeagent_heat_reference import PINNED_DATASET_SHA256, evaluate_temperature, sample_temperature
from scripts.run_pdeagent_heat import evaluation_gates, run_batch, run_case


def heat_case(case_id="heat_fixture", dim=2):
    grid = {"bbox": [0, 1] * dim, "nx": 2, "ny": 3}
    if dim == 3:
        grid["nz"] = 4
    return {
        "id": case_id,
        "oracle_config": {
            "domain": {"type": "unit_square" if dim == 2 else "unit_cube"},
            "pde": {
                "type": "heat", "time": {"t_end": 0.1, "dt": 0.01},
                "manufactured_solution": {"u": "x+10*y" if dim == 2 else "x+10*y+100*z"},
            },
            "bc": {"dirichlet": {"on": "all", "value": "0.0"}},
            "output": {"format": "npz", "grid": grid},
            "reference_config": {"workdir": "hidden_reference_sentinel"},
        },
        "evaluation_config": {"accuracy_tolerance": 10, "time_tolerance": 3, "timeout_sec": 300},
    }


class HeatBatchTests(unittest.TestCase):
    def test_public_problem_excludes_reference_and_normalizes_defaults(self):
        spec = public_heat_input(heat_case(dim=3))
        prompt = heat_prompt(spec)
        self.assertNotIn("hidden_reference_sentinel", prompt)
        self.assertNotIn("100*z", prompt)
        self.assertEqual(set(spec), {"case_id", "dimension", "origin", "size", "k", "source", "initial",
                                     "boundary", "t_end", "dt_hint", "grid"})
        dsl = HeatDSL.from_dict(heat_dsl(spec))
        self.assertEqual(dsl.domain.mesh.resolution, [12, 12, 12])
        self.assertEqual(dsl.physics.source.value, 0)
        self.assertEqual(dsl.physics.initial_temperature, 0)

    def test_selection_rejects_unsafe_and_mismatched_ids(self):
        entries = [heat_case("plane"), heat_case("cube", 3)]
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "benchmark_v2.jsonl"
            dataset.write_text("\n".join(map(json.dumps, entries)))
            self.assertEqual([case["id"] for case in select_heat_cases(dataset, dimension=3)], ["cube"])
            for name, dim in (("../plane", 2), ("missing", 2), ("cube", 2)):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    select_heat_cases(dataset, dimension=dim, case_ids=[name])

    def test_native_sampling_includes_boundary_and_x_varies_fastest(self):
        case = heat_case(dim=3)
        with tempfile.TemporaryDirectory() as folder, patch(
            "scripts.pdeagent_heat_reference.probe_field",
            side_effect=lambda _mesh, _gf, points: [x + 10*y + 100*z for x, y, z in points],
        ) as sample:
            path = Path(folder) / "solution.npz"
            field = sample_temperature(case, Path("a.mesh"), Path("a.gf"), path)
            self.assertEqual(sample.call_args.args[2][:4], [(0, 0, 0), (1, 0, 0), (0, 0.5, 0), (1, 0.5, 0)])
            with np.load(path) as artifact:
                self.assertEqual(artifact["u"].shape, (4, 3, 2))
                self.assertEqual(artifact["u"][-1, -1, -1], 111)
            self.assertEqual(evaluate_temperature(case, field, dataset_sha256="fixture")["relative_l2"], 0)

    def test_missing_and_inconsistent_references_are_distinct_from_scoring(self):
        missing = heat_case()
        missing["oracle_config"]["pde"].pop("manufactured_solution")
        self.assertEqual(evaluate_temperature(missing, np.zeros((3, 2)), dataset_sha256="fixture")["status"],
                         "reference_unavailable")
        known = heat_case("heat_3d_basic_decay", 3)
        evidence = evaluate_temperature(known, np.zeros((4, 3, 2)), dataset_sha256=PINNED_DATASET_SHA256)
        self.assertEqual(evidence["status"], "reference_inconsistent")
        self.assertIsNone(evidence["accuracy_pass"])

    def test_calibrated_thresholds_and_parallel_time_policy(self):
        case = deepcopy(heat_case())
        oracle = {"reference": [1] * 6, "reference_shape": [3, 2], "error": 0.0001, "time": 0.5}
        score = evaluate_temperature(case, np.ones((3, 2)), dataset_sha256="fixture", oracle=oracle)
        self.assertAlmostEqual(score["accuracy_target"], 1e-3)
        self.assertTrue(score["accuracy_pass"])
        row = {"evaluation": score, "execute_seconds": 1.3}
        self.assertTrue(evaluation_gates(row, case, oracle, jobs=1)["adapted_pass"])
        self.assertIsNone(evaluation_gates(row, case, oracle, jobs=2)["adapted_pass"])


class HeatBatchFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_authentication_skips_later_model_calls_only(self):
        async def execute(case, mode, work, *_):
            row = {"case_id": case["id"], "mode": mode, "flow_seconds": 1,
                   "status": "done", "flow_completed": True, "evaluation": {"status": "not_run"}}
            if mode == "nl":
                row.update(status="halt", flow_completed=False, api_status=401, halt_reason="invalid token")
            return row

        args = SimpleNamespace(mode="both", jobs=1, benchmark=Path("benchmark"),
                               oracle_python=None, accuracy_mode="report")
        with tempfile.TemporaryDirectory() as folder, patch(
            "scripts.run_pdeagent_heat.run_case", side_effect=execute,
        ) as run:
            rows = await run_batch(args, [heat_case("first"), heat_case("second")], Path(folder), "test")
            self.assertEqual(run.call_count, 3)
            self.assertEqual(rows["second", "dsl"]["status"], "done")
            self.assertEqual(rows["second", "nl"]["status"], "skipped_api_auth")

    async def test_fixed_report_locks_time_step_before_sanity(self):
        args = SimpleNamespace(accuracy_mode="report", jobs=1)
        with tempfile.TemporaryDirectory() as folder, patch(
            "scripts.run_pdeagent_heat.run_repair_loop", return_value={"status": "halt", "trace": []},
        ) as run:
            await run_case(heat_case(), "dsl", Path(folder) / "case", args, "test", None)
            policy = run.call_args.kwargs["accuracy_policy"]
            self.assertFalse(policy.allow_time_step_change)
            self.assertFalse(policy.allow_order_increase)


if __name__ == "__main__":
    unittest.main()
