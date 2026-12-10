"""Spatial and space-time formula syntax and HeatDSL constraints."""

import math
import unittest

from pydantic import ValidationError

from agent_mfem.dsl import FieldExpression, HeatDSL, TimeExpression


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

    def test_additional_functions_have_bounds_and_cpp_lowering(self):
        expr = FieldExpression(expression="sqrt(x**2)+log(1+y)+abs(t-1)")
        lo, hi = expr.bounds([-2, 0], [5, 1], t_start=0.5, t_end=1.5)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 3.5 + math.log(2))
        for cpp_function in ("std::sqrt", "std::log", "std::fabs"):
            self.assertIn(cpp_function, expr.to_cpp())
        self.assertEqual(FieldExpression(expression="abs(x)").bounds([-3, 0], [2, 1]), (1, 3))

    def test_domains_of_sqrt_and_log_are_checked_over_the_requested_time_interval(self):
        origin, size = [0, 0], [1, 1]
        with self.assertRaisesRegex(ValueError, "sqrt argument must remain nonnegative"):
            FieldExpression(expression="sqrt(t-1)").bounds(origin, size, t_end=4)
        expr = FieldExpression(expression="log(t-1)")
        with self.assertRaisesRegex(ValueError, "log argument must remain strictly positive"):
            expr.bounds(origin, size, t_start=1, t_end=4)
        self.assertEqual(expr.bounds(origin, size, t_start=2, t_end=4), (0.0, math.log(3)))
        for start, end in ((-1, 4), (4, 2), (math.inf, math.inf), (0, math.nan)):
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(ValueError, "time interval"):
                    expr.bounds(origin, size, t_start=start, t_end=end)

    def test_time_only_expression_retains_its_original_function_whitelist(self):
        for name in ("sqrt", "log", "abs"):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                TimeExpression(expression=f"{name}(1+t)")

    def test_named_face_bounds_use_absolute_coordinates_and_time(self):
        origin, size = [1, 2, 3], [2, 4, 6]
        expr = FieldExpression(expression="x + 2*y + 3*z + t")
        for face, expected in (
            ("left", (14, 42)), ("right", (16, 44)),
            ("front", (14, 36)), ("back", (22, 44)),
            ("bottom", (14, 26)), ("top", (32, 44)),
        ):
            with self.subTest(face=face):
                self.assertEqual(expr.bounds(origin, size, t_end=2, face=face), expected)
        with self.assertRaisesRegex(ValueError, "face.*not valid"):
            FieldExpression(expression="x").bounds([0, 0], [1, 1], face="back")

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
            "__import__('os')", "math.sin(x)", "position(0)", "x.__class__", "tan(x)",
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
        z = FieldExpression(expression="z")
        self.assertIsNone(z.validate_dimension(3))
        with self.assertRaisesRegex(ValueError, "variable z requires a 3D domain"):
            z.validate_dimension(2)
        with self.assertRaisesRegex(ValueError, "requires a 2D or 3D domain"):
            expr.validate_dimension(1)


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

    def test_gmsh_initial_formula_requires_generated_geometry(self):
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


class MaterialAndBoundaryExpressionTests(unittest.TestCase):
    def test_variable_conductivity_is_positive_and_round_trips(self):
        raw = heat_model()
        raw["physics"]["material"]["conductivity"] = expression("1 + 0.3*cos(pi*x)*cos(pi*y)")
        dsl = HeatDSL.model_validate(raw)
        conductivity = dsl.physics.material.conductivity
        self.assertIsInstance(conductivity, FieldExpression)
        self.assertEqual(conductivity.bounds(dsl.domain.origin, dsl.domain.size), (0.7, 1.3))
        self.assertEqual(HeatDSL.model_validate(dsl.normalized()), dsl)

    def test_conductivity_checks_space_dimension_time_and_finite_scale(self):
        for formula, message in (
            ("x-1", "strictly positive"), ("1+t", "cannot use t"),
            ("1+z", "variable z requires a 3D domain"), ("1/(x-2)", "denominator"),
            ("1e308", "nonfinite dt"),
        ):
            with self.subTest(formula=formula):
                raw = heat_model()
                raw["physics"]["material"]["conductivity"] = expression(formula)
                raw["numerics"]["time"] = {"t_end": 4, "dt": 2}
                with self.assertRaisesRegex(ValidationError, message):
                    HeatDSL.model_validate(raw)

    def test_conductivity_formula_cannot_be_ignored_on_gmsh(self):
        raw = heat_model()
        raw["domain"]["mesh"]["backend"] = "gmsh"
        material = raw["physics"]["material"]
        raw["physics"]["regions"] = [{"name": "solid", **material}]
        material["conductivity"] = expression("1+x")
        with self.assertRaisesRegex(ValidationError, "conductivity expression requires a single builtin material"):
            HeatDSL.model_validate(raw)

    def test_boundary_formula_checks_only_its_face_and_round_trips(self):
        raw = heat_model()
        # x=2 is inside the rectangle but is not on the left face (x=1).
        raw["physics"]["boundary"]["left"]["temperature"] = expression("1/(x-2)+y+t")
        dsl = HeatDSL.model_validate(raw)
        self.assertIsInstance(dsl.physics.boundary["left"].temperature, FieldExpression)
        self.assertEqual(HeatDSL.model_validate(dsl.normalized()), dsl)
        raw["physics"]["boundary"]["top"] = raw["physics"]["boundary"].pop("left")
        with self.assertRaisesRegex(ValidationError, "physics.boundary.top.temperature:.*denominator"):
            HeatDSL.model_validate(raw)

    def test_steady_boundary_accepts_spatial_formula_and_rejects_time(self):
        raw = heat_model(transient=False)
        boundary = raw["physics"]["boundary"]["left"]
        boundary["temperature"] = expression("20+y")
        self.assertIsInstance(HeatDSL.model_validate(raw).physics.boundary["left"].temperature, FieldExpression)
        boundary["temperature"] = expression("20+y+t")
        with self.assertRaisesRegex(ValidationError, "expression using t requires transient_heat"):
            HeatDSL.model_validate(raw)

    def test_legacy_time_boundary_and_generated_gmsh_field_expression(self):
        raw = heat_model()
        raw["domain"]["mesh"]["backend"] = "gmsh"
        raw["physics"]["regions"] = [{"name": "solid", **raw["physics"].pop("material")}]
        boundary = raw["physics"]["boundary"]["left"]
        boundary["temperature"] = expression("20+2*t")
        self.assertIsInstance(HeatDSL.model_validate(raw).physics.boundary["left"].temperature, TimeExpression)
        boundary["temperature"] = expression("20+y+t")
        self.assertIsInstance(HeatDSL.model_validate(raw).physics.boundary["left"].temperature, FieldExpression)
        raw["domain"]["mesh"].update(geometry="file", geo_file="external.geo")
        with self.assertRaisesRegex(ValidationError, "physics.boundary.left.temperature expression needs generated geometry"):
            HeatDSL.model_validate(raw)


if __name__ == "__main__":
    unittest.main()
