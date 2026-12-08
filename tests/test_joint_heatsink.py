import json
import re
import unittest

from agent_mfem.dsl import HeatDSL, render
from scripts.run_joint_heatsink import CASE, exact_top_mean, grade, summarize


class JointHeatsinkTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((CASE / "frozen.json").read_text())
        self.contract = json.loads((CASE / "contract.json").read_text())

    def test_freeze_and_flux_direction(self):
        self.assertEqual(grade(self.raw, self.contract), {})
        self.raw["physics"]["boundary"]["top"]["flux"] *= -1
        self.assertEqual(set(grade(self.raw, self.contract)), {"physics.boundary.top"})

    def test_metal_preserves_requested_solve_limits(self):
        self.raw["numerics"]["solver"].update(backend="metal_uma", tol=3e-6, max_iter=37)
        code = render(HeatDSL.from_dict(self.raw)).code
        tol = re.search(r"SetRelTol\(([^)]+)\)", code)
        self.assertEqual(float(tol[1]), 3e-6)
        self.assertIn("SetMaxIter(37)", code)

    def test_top_mean_and_failed_pair(self):
        self.assertAlmostEqual(exact_top_mean(), 49.08718941, places=7)
        pairs = [{"side": 8, "passed": True}, {"side": 8, "passed": False}]
        self.assertEqual(summarize(pairs, 2.5), [{"side": 8, "passed": 1, "pairs": 2}])
