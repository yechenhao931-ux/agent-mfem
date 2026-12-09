import unittest

from agent_mfem.agent.dsl_fixer import validate_thermal_conditions
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL
from scripts.verify_time_boundary_loads import model


class FieldExpressionDiagnosisTests(unittest.TestCase):
    def test_initial_expression_contributes_physical_box_extrema(self):
        raw = model()
        raw["domain"].update(origin=[2, -1], size=[3, 2])
        raw["physics"]["initial_temperature"] = {"type": "expression", "expression": "10+3*x"}
        dsl = HeatDSL.model_validate(raw)
        result = phys_check({"converged": True, "T_min": 17, "T_max": 24}, dsl)
        self.assertEqual(result.expected_bounds, (16.0, 25.0))
        self.assertTrue(result.ok, result.failures)
        overshoot = phys_check({"converged": True, "T_min": 17, "T_max": 30}, dsl)
        self.assertFalse(overshoot.ok)
        self.assertIn("out_of_bounds", overshoot.failures[0])

    def test_only_identically_zero_source_bounds_keep_passive_envelope(self):
        raw = model()
        raw["physics"]["boundary"] = {"left": {"type": "dirichlet", "temperature": 20}}
        diag = {"converged": True, "T_min": 15, "T_max": 25}
        for expression, bounds in (("0*t", (20.0, 20.0)), ("t", None),
                                   ("-t", None), ("x-0.5", None)):
            with self.subTest(expression=expression):
                raw["physics"]["source"] = {"type": "expression", "expression": expression}
                result = phys_check(diag, HeatDSL.model_validate(raw))
                self.assertEqual(result.expected_bounds, bounds)
                self.assertEqual(result.ok, bounds is None)

    def test_repairs_protect_prescribed_initial_and_source_formulas(self):
        raw = model()
        raw["physics"]["initial_temperature"] = {"type": "expression", "expression": "20+x"}
        raw["physics"]["source"] = {"type": "expression", "expression": "x+t"}
        dsl = HeatDSL.model_validate(raw)
        raw["numerics"]["time"]["dt"] /= 2
        self.assertEqual(validate_thermal_conditions(dsl, HeatDSL.model_validate(raw)), [])
        raw["physics"]["initial_temperature"]["expression"] = "20+2*x"
        raw["physics"]["source"]["expression"] = "x-t"
        problems = validate_thermal_conditions(dsl, HeatDSL.model_validate(raw))
        self.assertEqual({issue.split(":")[0] for issue in problems},
                         {"physics.initial_temperature", "physics.source"})
