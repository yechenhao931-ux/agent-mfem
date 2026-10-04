"""A controlled runtime failure must be repaired without changing the problem."""
import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.runner import is_built, mfem_dir
from scripts.verify_solver_budget_repair import (
    EXACT, FIXTURE, field_error, only_budget_changed, verify,
)


class SolverBudgetFixtureTest(unittest.TestCase):
    def test_fault_is_schema_valid_and_not_a_sanity_failure(self):
        dsl = HeatDSL.from_dict(json.loads(FIXTURE.read_text()))
        self.assertEqual(dsl.numerics.solver.max_iter, 2)
        self.assertFalse([i for i in sanity_check(dsl).issues if i.level in ("warning", "error")])

    def test_oracle_rejects_wrong_missing_or_nonfinite_fields(self):
        self.assertTrue(field_error(EXACT)["passed"])
        for values in ([20.0] * len(EXACT), [], [None] * len(EXACT),
                       [float("nan")] * len(EXACT), [float("inf")] * len(EXACT)):
            self.assertFalse(field_error(values)["passed"])

    def test_changing_physics_or_loosening_tolerance_is_not_a_valid_repair(self):
        before = HeatDSL.from_dict(json.loads(FIXTURE.read_text())).normalized()
        after = copy.deepcopy(before)
        after["numerics"]["solver"]["max_iter"] = 1000
        self.assertTrue(only_budget_changed(before, after))
        for key, value in (("tol", 1e-6), ("preconditioner", "none")):
            bad = copy.deepcopy(after)
            bad["numerics"]["solver"][key] = value
            self.assertFalse(only_budget_changed(before, bad))
        after["physics"]["boundary"]["left"]["temperature"] = 90
        self.assertFalse(only_budget_changed(before, after))


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class SolverBudgetIntegrationTest(unittest.TestCase):
    def test_three_arm_repair_experiment(self):
        with tempfile.TemporaryDirectory(prefix="test_solver_budget_") as directory:
            result = asyncio.run(verify(Path(directory)))
            self.assertTrue(result["passed"], result["checks"])
            self.assertEqual(result["llm_calls"], 0)


if __name__ == "__main__":
    unittest.main()
