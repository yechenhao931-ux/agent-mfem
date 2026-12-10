import unittest

from agent_mfem.agent.dsl_fixer import validate_thermal_conditions
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from scripts.verify_time_boundary_loads import model


class FieldExpressionDiagnosisTests(unittest.TestCase):
    def test_dirichlet_expression_bounds_are_evaluated_on_the_face(self):
        raw = model()
        raw["domain"].update(origin=[2, -1], size=[3, 2])
        raw["numerics"]["time"] = {"t_end": 2, "dt": 0.5}
        raw["physics"]["boundary"] = {"left": {"type": "dirichlet", "temperature": {
            "type": "expression", "expression": "20+1000*(x-2)+3*y+4*t",
        }}}
        dsl = HeatDSL.model_validate(raw)
        result = phys_check({"converged": True, "T_min": 17, "T_max": 31}, dsl)
        self.assertEqual(result.expected_bounds, (17.0, 31.0))
        self.assertTrue(result.ok, result.failures)
        overshoot = phys_check({"converged": True, "T_min": 17, "T_max": 40}, dsl)
        self.assertFalse(overshoot.ok)
        self.assertIn("out_of_bounds", overshoot.failures[0])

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

    def test_sanity_uses_the_formula_conductivity_range_and_maximum_diffusivity(self):
        raw = model()
        raw["physics"]["material"]["conductivity"] = {"type": "expression", "expression": "1+9999*x"}
        report = sanity_check(HeatDSL.model_validate(raw))
        conductivity = next(i for i in report.issues if i.field == "physics.material.conductivity")
        self.assertEqual(conductivity.level, "warning")
        self.assertEqual(conductivity.value["spatial_bounds"], [1.0, 10000.0])
        fo_issue = next(i for i in report.issues if i.code == "time_step_underresolved")
        self.assertAlmostEqual(fo_issue.value["alpha"], 10000 / 6)
        self.assertAlmostEqual(fo_issue.value["fourier_number"], (10000 / 6) * 0.1 / 0.5**2, places=6)

    def test_repairs_protect_conductivity_formulas_while_allowing_numeric_corrections(self):
        raw = model()
        numeric = HeatDSL.model_validate(raw)
        raw["physics"]["material"]["conductivity"] = 2.0
        self.assertEqual(validate_thermal_conditions(numeric, HeatDSL.model_validate(raw)), [])

        raw["physics"]["material"]["conductivity"] = {"type": "expression", "expression": "1+x"}
        spatial = HeatDSL.model_validate(raw)
        problems = validate_thermal_conditions(numeric, spatial)
        self.assertEqual([issue.split(":")[0] for issue in problems],
                         ["physics.material.conductivity"])
        raw["numerics"]["time"]["dt"] /= 2
        self.assertEqual(validate_thermal_conditions(spatial, HeatDSL.model_validate(raw)), [])
        for conductivity in (2.0, {"type": "expression", "expression": "1+2*x"}):
            with self.subTest(conductivity=conductivity):
                raw["physics"]["material"]["conductivity"] = conductivity
                problems = validate_thermal_conditions(spatial, HeatDSL.model_validate(raw))
                self.assertEqual([issue.split(":")[0] for issue in problems],
                                 ["physics.material.conductivity"])
