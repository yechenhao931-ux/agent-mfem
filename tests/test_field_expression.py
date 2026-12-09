"""Spatial and space-time formula syntax and HeatDSL constraints."""

import math
import unittest

from pydantic import ValidationError

from agent_mfem.dsl import FieldExpression, HeatDSL


def expression(text: str) -> dict[str, str]:
    return {"type": "expression", "expression": text}


def heat_model(*, transient: bool = True) -> dict:
    raw = {
        "problem": {"type": "transient_heat" if transient else "steady_heat"},
        "domain": {
            "dim": 2, "shape": "rectangle", "origin": [1, 2], "size": [2, 4],
            "mesh": {"element": "quad", "resolution": [4, 4]},
        },
        "physics": {
            "material": {"conductivity": 1, "density": 2, "specific_heat": 3},
            "boundary": {"left": {"type": "dirichlet", "temperature": 10}},
        },
    }
    if transient:
        raw["physics"]["initial_temperature"] = 10
        raw["numerics"] = {"time": {"t_end": 0.29, "dt": 0.1}}
    return raw


class FieldExpressionTests(unittest.TestCase):
    def test_bounds_and_cpp_use_global_coordinates(self):
        expr = FieldExpression(expression=" 20+x+2*y+3*z-t**2 ")
        self.assertTrue(expr.uses_time)
        self.assertEqual(expr.bounds([1, 2, 3], [2, 4, 6], t_end=2), (30, 62))
        for coordinate in ("position(0)", "position(1)", "position(2)", "std::pow(t, 2)"):
            self.assertIn(coordinate, expr.to_cpp())
        self.assertEqual(expr.expression, "20+x+2*y+3*z-t**2")
        self.assertEqual(FieldExpression.model_validate_json(expr.model_dump_json()), expr)

    def test_interval_operations_and_integer_powers(self):
        squared = FieldExpression(expression="x**2")
        self.assertEqual(squared.bounds([-2, 1], [5, 1]), (0, 9))
        self.assertFalse(squared.uses_time)
        self.assertEqual(FieldExpression(expression="x**-2").bounds([-2, 1], [1, 1]), (0.25, 1))
        expr = FieldExpression(expression="exp(-t)*sin(pi*x)*cos(pi*y)+1/2")
        self.assertEqual(expr.bounds([0, 0], [1, 1], t_end=1), (-0.5, 1.5))

    def test_budget_can_encode_expanded_manufactured_sources(self):
        # A termwise manufactured source can exceed the time-only expression limits.
        formula = "+".join(f"{i:.8f}*sin(pi*x)*cos(pi*y)*exp(-t)" for i in range(1, 10))
        self.assertGreater(len(formula), 294)
        expr = FieldExpression(expression=formula)
        self.assertEqual(expr.bounds([0, 0], [1, 1], t_end=1), (-45, 45))
        with self.assertRaisesRegex(ValidationError, "AST nodes"):
            FieldExpression(expression="x+" * 100 + "x")
        with self.assertRaises(ValidationError):
            FieldExpression(expression=" " * 1024 + "x")

    def test_unsupported_syntax_and_unknown_fields_are_rejected(self):
        for formula in (
            "__import__('os')", "math.sin(x)", "position(0)", "x.__class__", "abs(x)",
            "sin(x,t)", "cos(x=x)", "x^2", "x**t", "x**2.0", "x**(1+1)", "x**17",
            "x**-17", "x**True", "True", "1e309", "a+x",
        ):
            with self.subTest(formula=formula), self.assertRaises(ValidationError):
                FieldExpression(expression=formula)
        with self.assertRaises(ValidationError):
            FieldExpression.model_validate({"expression": "x", "unknown": True})

    def test_singular_nonfinite_and_wrong_dimension_are_rejected(self):
        for formula in ("1/x", "x**-2", "exp(-exp(10000*x))", "(1e308*x)*0", "z"):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                FieldExpression(expression=formula).bounds([-1, 0], [3, 1])
        expr = FieldExpression(expression="1+x")
        with self.assertRaises(ValueError):
            expr.bounds([0], [1, 2])
        with self.assertRaises(ValueError):
            expr.bounds([0, 0], [1, math.inf])
        with self.assertRaises(ValueError):
            expr.bounds([0, 0], [1, 2], t_end=-1)


class FieldExpressionDSLTests(unittest.TestCase):
    def test_manufactured_transient_validation_and_round_trip(self):
        raw = heat_model()
        raw["physics"]["initial_temperature"] = expression("sin(pi*x)*sin(pi*y)")
        raw["physics"]["source"] = expression("(2*pi**2-1)*exp(-t)*sin(pi*x)*sin(pi*y)")
        dsl = HeatDSL.model_validate(raw)
        self.assertIsInstance(dsl.physics.initial_temperature, FieldExpression)
        self.assertIsInstance(dsl.physics.source, FieldExpression)
        self.assertEqual(dsl.normalized()["physics"]["source"], raw["physics"]["source"])
        self.assertEqual(HeatDSL.model_validate(dsl.normalized()), dsl)

    def test_legacy_scalar_initial_and_implicit_constant_source(self):
        raw = heat_model()
        raw["physics"]["source"] = {"value": 15}
        dsl = HeatDSL.model_validate(raw)
        self.assertEqual(dsl.physics.initial_temperature, 10)
        self.assertEqual(dsl.physics.source.value, 15)

    def test_context_specific_coordinate_and_time_rules(self):
        for transient, field, formula, message in (
            (True, "initial_temperature", "x+t", "initial_temperature expression cannot use t"),
            (True, "initial_temperature", "z", "variable z requires a 3D domain"),
            (True, "source", "z+t", "variable z requires a 3D domain"),
            (False, "source", "x+t", "source expression using t requires transient_heat"),
            (False, "initial_temperature", "x", "initial_temperature expression requires transient_heat"),
        ):
            with self.subTest(transient=transient, field=field, formula=formula):
                raw = heat_model(transient=transient)
                raw["physics"][field] = expression(formula)
                with self.assertRaisesRegex(ValidationError, message):
                    HeatDSL.model_validate(raw)

        raw = heat_model(transient=False)
        raw["physics"]["source"] = expression("x+y")
        self.assertFalse(HeatDSL.model_validate(raw).physics.source.uses_time)

    def test_source_checks_rounded_final_step_and_global_origin(self):
        raw = heat_model()
        self.assertGreater(HeatDSL.model_validate(raw).numerics.time.simulation_horizon(), 0.29)
        raw["physics"]["source"] = expression("1/(t-0.295)")
        with self.assertRaisesRegex(ValidationError, "source: Expression denominator may reach zero"):
            HeatDSL.model_validate(raw)
        raw["physics"]["source"] = expression("1/(x-2)")
        with self.assertRaisesRegex(ValidationError, "source: Expression denominator may reach zero"):
            HeatDSL.model_validate(raw)

    def test_generated_gmsh_allows_initial_formula_only(self):
        raw = heat_model()
        raw["domain"]["mesh"]["backend"] = "gmsh"
        raw["physics"]["regions"] = [{"name": "solid", **raw["physics"].pop("material")}]
        raw["physics"]["initial_temperature"] = expression("x-y")
        self.assertIsInstance(HeatDSL.model_validate(raw).physics.initial_temperature, FieldExpression)

        raw["physics"]["source"] = expression("x+y")
        with self.assertRaisesRegex(ValidationError, "source expression requires a single builtin material"):
            HeatDSL.model_validate(raw)

        raw["physics"].pop("source")
        raw["domain"]["mesh"].update(geometry="file", geo_file="external.geo")
        with self.assertRaisesRegex(ValidationError, "needs generated geometry"):
            HeatDSL.model_validate(raw)


if __name__ == "__main__":
    unittest.main()
