"""case102 keeps case100 physics but permits adaptive spatial discretization."""
import json
from pathlib import Path
import unittest

from agent_mfem.accuracy import AccuracyPolicy, allowed_candidates, constrain_policy
from agent_mfem.dsl import HeatDSL


ROOT = Path(__file__).resolve().parents[1]


class Case102Tests(unittest.TestCase):
    def test_physical_requirement_is_unchanged(self):
        original = (ROOT / "case/case100/prompt.txt").read_text()
        adaptive = (ROOT / "case/case102/prompt.txt").read_text()
        self.assertEqual(original.splitlines()[:4], adaptive.splitlines()[:4])
        self.assertNotIn("[40,20,4]", adaptive)
        self.assertNotIn("一阶", adaptive)
        for constraint in ("后向欧拉", "固定时间步长 1000 ms", "每隔 10 秒保存"):
            self.assertIn(constraint, adaptive)

    def test_prompt_permits_both_accuracy_actions(self):
        prompt = (ROOT / "case/case102/prompt.txt").read_text()
        policy = constrain_policy(AccuracyPolicy(mode="adaptive"), prompt)
        self.assertTrue(policy.allow_mesh_refinement)
        self.assertTrue(policy.allow_order_increase)
        # An example DSL only exercises the action filter; it is not an answer
        # supplied to the Agent and does not prescribe case102's initial mesh.
        raw = json.loads((ROOT / "examples/transient_heat_multi_through_holes_3d.json").read_text())
        dsl = HeatDSL.from_dict(raw)
        candidates = allowed_candidates(dsl, 3886, policy)
        self.assertEqual({c["path"] for c in candidates},
                         {"domain.mesh.refine", "numerics.fem.order"})


if __name__ == "__main__":
    unittest.main()
