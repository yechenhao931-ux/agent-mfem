"""Protect the adaptive example's permissions and immutable physical problem."""
import copy
from pathlib import Path
import unittest

from agent_mfem.accuracy import AccuracyPolicy, allowed_candidates, constrain_policy
from agent_mfem.dsl import HeatDSL
from scripts.run_case111_adaptive import check_problem, initial_dsl

ROOT = Path(__file__).resolve().parents[1]


class Case111Tests(unittest.TestCase):
    def test_prompt_unlocks_h_and_p_but_original_case110_stays_locked(self):
        policy = AccuracyPolicy()
        adaptive = constrain_policy(policy, (ROOT / "case/case111/prompt.txt").read_text())
        fixed = constrain_policy(policy, (ROOT / "case/case110/prompt.txt").read_text())
        self.assertTrue(adaptive.allow_mesh_refinement)
        self.assertTrue(adaptive.allow_order_increase)
        self.assertFalse(fixed.allow_mesh_refinement)
        self.assertFalse(fixed.allow_order_increase)
        dsl = initial_dsl()
        self.assertEqual(dsl.numerics.fem.order, 1)
        self.assertEqual(dsl.domain.mesh.refine, 0)
        self.assertEqual({c["path"] for c in allowed_candidates(dsl, 1189, adaptive)},
                         {"domain.mesh.refine", "numerics.fem.order"})

    def test_audit_allows_discretization_but_rejects_changed_load_or_cooling(self):
        raw = initial_dsl().normalized()
        raw["domain"]["mesh"]["refine"] = 1
        raw["numerics"]["fem"]["order"] = 2
        self.assertTrue(check_problem(HeatDSL.from_dict(raw)))
        changed = copy.deepcopy(raw)
        changed["physics"]["boundary"]["bottom"]["flux"] = 0
        self.assertFalse(check_problem(HeatDSL.from_dict(changed)))
        changed = copy.deepcopy(raw)
        changed["physics"]["boundary"]["front"]["h"] = 1
        self.assertFalse(check_problem(HeatDSL.from_dict(changed)))


if __name__ == "__main__":
    unittest.main()
