import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent_mfem import temporal
from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.flow.pipeline import run_repair_loop
from agent_mfem.runner import RunReport


ROOT = Path(__file__).resolve().parents[1]


def fixture():
    raw = {"domain": {"dim": 2, "shape": "rectangle", "size": [1, 1], "mesh": {"element": "quad", "resolution": [2, 2]}},
           "problem": {"type": "transient_heat"},
           "physics": {"material": {"conductivity": 1, "density": 1, "specific_heat": 1},
                       "initial_temperature": 0},
           "numerics": {"time": {"dt": 1, "t_end": 2}}, "output": {"name": "heat", "save_every": 1}}
    return HeatDSL.from_dict(raw)


class TemporalCheckTests(unittest.TestCase):
    def test_permission_and_schedule(self):
        policy = AccuracyPolicy(temporal_target_k=.1, temporal_adapt=True)
        intent = (ROOT / "case/case119/prompt.txt").read_text()
        self.assertFalse(constrain_policy(policy, intent).temporal_adapt)
        self.assertFalse(constrain_policy(policy, "不可以减小时间步长。").temporal_adapt)
        self.assertTrue(constrain_policy(policy, "允许减小时间步长。").temporal_adapt)
        dsl = fixture()
        self.assertNotIn(temporal.TRACE, render(dsl).code)
        self.assertIn(temporal.TRACE, render(dsl, temporal_trace=True).code)
        half = temporal.halved_dsl(dsl, 9)
        self.assertEqual((half.numerics.time.dt, half.output.save_every), (.5, 2))
        with self.assertRaisesRegex(ValueError, "budget"):
            temporal.halved_dsl(dsl, 100_000_000)
        raw = dsl.normalized()
        raw["numerics"]["time"]["dt"] = .7
        with self.assertRaisesRegex(ValueError, "physical time"):
            temporal.halved_dsl(HeatDSL.from_dict(raw), 9)

    def test_middle_of_step_peak_and_data_integrity(self):
        dsl = fixture()
        with tempfile.TemporaryDirectory() as td:
            base, fine = Path(td), Path(td) / "half"
            fine.mkdir()
            for folder in [base, fine]:
                (folder / "heat.mesh").write_text("mesh")
            coords_initial = [[0, 1], [0, 1], [0, 0]]
            np.array(coords_initial + [[2, 3], [0, 0]], dtype="d").tofile(base / temporal.TRACE)
            values = np.array(coords_initial + [[7, 0], [2, 4], [0, 0], [0, 0]], dtype="d")
            values.tofile(fine / temporal.TRACE)
            result = temporal.compare(base, fine, dsl, 2)
            self.assertEqual((result["field_delta_k"], result["peak_delta_k"]), (1, 4))
            self.assertEqual((result["worst_time_s"], result["worst_xyz"]), (1, [1, 1]))
            values[3, 0] = np.nan
            values.tofile(fine / temporal.TRACE)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                temporal.compare(base, fine, dsl, 2)
            values[:-1].tofile(fine / temporal.TRACE)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                temporal.compare(base, fine, dsl, 2)
            (fine / "heat.mesh").write_text("different mesh")
            with self.assertRaisesRegex(ValueError, "meshes"):
                temporal.compare(base, fine, dsl, 2)

    def test_flow_budget_and_locked_result(self):
        def solve(dsl, *args, **kwargs):
            dt = dsl.numerics.time.dt
            return RunReport(True, "done", True, "", 0, False, "", "",
                             dict(steps=round(2 / dt), ndofs=9, converged=True,
                                  nonfinite_nodes=0, T_min=0, T_max=0, T_mean=0))

        for adaptive, stop, selected in [(False, "temporal_target_unmet_at_requested_dt", 1.0),
                                          (True, "temporal_pair_budget_exhausted", .5)]:
            with self.subTest(adaptive=adaptive), tempfile.TemporaryDirectory() as td:
                evidence = dict(coarse_dt_s=1, fine_dt_s=.5, field_delta_k=2, peak_delta_k=0)
                policy = AccuracyPolicy(enabled=False, temporal_target_k=.1, temporal_max_pairs=1,
                                        temporal_adapt=adaptive)
                with patch("agent_mfem.runner.probe_dsl", side_effect=solve), \
                     patch.object(temporal, "solve_half", side_effect=solve), \
                     patch.object(temporal, "compare", return_value=evidence), patch.object(temporal, "publish"):
                    state = asyncio.run(run_repair_loop(fixture(), None, Path(td), enable_sanity=False,
                                                        accuracy_policy=policy))
                self.assertEqual(state.get("halt_reason"), stop)
                self.assertEqual(state["dsl"].numerics.time.dt, selected)
                self.assertEqual(len(state["numerical_history"]), 2)
                self.assertEqual(state["accuracy"].temporal_status, "needs_refinement")
