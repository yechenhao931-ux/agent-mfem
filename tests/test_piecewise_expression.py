"""Time-interval and HeatDSL validation for piecewise thermal data."""

import math
import unittest

from pydantic import ValidationError

from agent_mfem.dsl import HeatDSL, PiecewiseExpression
from tests.test_field_expression import expression, heat_model


def branch(start, end, value):
    return {"t_start": start, "t_end": end, "value": value}


def piecewise(*branches, default=0):
    return {"type": "piecewise", "branches": list(branches), "default": default}


class PiecewiseExpressionTests(unittest.TestCase):
    def test_interval_order_and_inputs_are_strict(self):
        for choices in (
            [], [branch(i, i + 1, 0) for i in range(33)], [branch(-1, 1, 0)],
            [branch(0, math.inf, 0)], [branch(0, 1, math.nan)], [branch(2, 2, 0)],
            [branch(0, 2, 0), branch(1, 3, 0)], [branch(2, 3, 0), branch(0, 1, 0)],
            [branch(0, 1, piecewise(branch(0, 1, 0)))],
        ):
            with self.subTest(choices=choices), self.assertRaises(ValidationError):
                PiecewiseExpression.model_validate(piecewise(*choices))
        with self.assertRaises(ValidationError):
            PiecewiseExpression.model_validate({"branches": [branch(0, 1, 0)]})
        with self.assertRaises(ValidationError):
            PiecewiseExpression.model_validate(piecewise(branch(0, 1, 0), default=math.inf))

    def test_half_open_switch_and_final_time_default(self):
        model = PiecewiseExpression.model_validate(piecewise(branch(0, 1, 2), default=100))
        self.assertEqual(model.bounds([0, 0], [1, 1], t_end=0), (2, 2))
        self.assertEqual(model.bounds([0, 0], [1, 1], t_end=0.99), (2, 2))
        self.assertEqual(model.bounds([0, 0], [1, 1], t_end=1), (2, 100))

        model = PiecewiseExpression.model_validate(piecewise(branch(0, 1, 2), branch(1, 2, 3), default=100))
        self.assertEqual(model.bounds([0, 0], [1, 1], t_end=1), (2, 3))
        self.assertEqual(model.bounds([0, 0], [1, 1], t_end=2), (2, 100))
        self.assertEqual(PiecewiseExpression.model_validate_json(model.model_dump_json()), model)
        self.assertTrue(model.uses_time)
        self.assertEqual(model.to_cpp(), "((t >= 0.0 && t < 1.0) ? 2.0 : ((t >= 1.0 && t < 2.0) ? 3.0 : 100.0))")

    def test_branch_formula_bounds_are_checked_only_where_active(self):
        model = PiecewiseExpression.model_validate(piecewise(
            branch(1, 2, expression("1/(t-0.5)")),
            branch(3, 4, expression("1/(t-3.5)")),
            default=expression("1/(t-1.5)"),
        ))
        self.assertEqual(model.bounds([0, 0], [1, 1], t_end=2), (-2, 2))
        with self.assertRaisesRegex(ValueError, "denominator"):
            model.bounds([0, 0], [1, 1], t_end=4)

        inactive = PiecewiseExpression.model_validate(piecewise(branch(10, 11, expression("x+z"))))
        with self.assertRaisesRegex(ValueError, "variable z requires a 3D domain"):
            inactive.bounds([0, 0], [1, 1], t_end=2)

    def test_spatial_branch_value_uses_only_named_face(self):
        model = PiecewiseExpression.model_validate(piecewise(
            branch(0, 1, expression("1/(x-2)+y+t")),
            default=99,
        ))
        self.assertEqual(model.bounds([1, 2], [2, 4], t_end=0.5, face="left"), (1, 5.5))
        with self.assertRaisesRegex(ValueError, "denominator"):
            model.bounds([1, 2], [2, 4], t_end=0.5, face="top")


class PiecewiseHeatDSLTests(unittest.TestCase):
    def test_source_and_dirichlet_round_trip_as_piecewise(self):
        raw = heat_model()
        raw["physics"]["source"] = piecewise(branch(0.1, 0.2, 500))
        raw["physics"]["boundary"]["left"]["temperature"] = piecewise(
            branch(0.1, 0.2, expression("20+y+t")), default=20,
        )
        dsl = HeatDSL.model_validate(raw)
        self.assertIsInstance(dsl.physics.source, PiecewiseExpression)
        self.assertIsInstance(dsl.physics.boundary["left"].temperature, PiecewiseExpression)
        self.assertEqual(HeatDSL.model_validate(dsl.normalized()), dsl)

    def test_piecewise_source_requires_tag_to_avoid_silent_default(self):
        raw = heat_model()
        body_source = piecewise(branch(0, 1, 500))
        del body_source["type"]
        raw["physics"]["source"] = body_source
        with self.assertRaisesRegex(ValidationError, "piecewise source requires type='piecewise'"):
            HeatDSL.model_validate(raw)
        body_source["type"] = "constant"
        with self.assertRaisesRegex(ValidationError, "piecewise source requires type='piecewise'"):
            HeatDSL.model_validate(raw)

    def test_piecewise_dirichlet_and_source_require_transient(self):
        schedule = piecewise(branch(0, 1, 2))
        raw = heat_model(transient=False)
        raw["physics"]["source"] = schedule
        with self.assertRaisesRegex(ValidationError, "physics.source.*requires transient_heat"):
            HeatDSL.model_validate(raw)
        raw["physics"].pop("source")
        raw["physics"]["boundary"]["left"]["temperature"] = schedule
        with self.assertRaisesRegex(ValidationError, "physics.boundary.left.temperature.*requires transient_heat"):
            HeatDSL.model_validate(raw)

    def test_rounded_final_step_is_checked(self):
        raw = heat_model()
        raw["physics"]["source"] = piecewise(branch(0, 0.295, 2), default=expression("1/(t-0.298)"))
        with self.assertRaisesRegex(ValidationError, "physics.source:.*denominator"):
            HeatDSL.model_validate(raw)

    def test_gmsh_allows_piecewise_dirichlet_only_on_generated_geometry(self):
        raw = heat_model()
        raw["domain"]["mesh"]["backend"] = "gmsh"
        raw["physics"]["regions"] = [{"name": "solid", **raw["physics"].pop("material")}]
        raw["physics"]["source"] = piecewise(branch(0, 1, 2))
        with self.assertRaisesRegex(ValidationError, "source expression requires a single builtin material"):
            HeatDSL.model_validate(raw)

        raw["physics"].pop("source")
        raw["physics"]["boundary"]["left"]["temperature"] = piecewise(branch(0, 1, 20))
        self.assertIsInstance(HeatDSL.model_validate(raw).physics.boundary["left"].temperature, PiecewiseExpression)
        raw["domain"]["mesh"].update(geometry="file", geo_file="external.geo")
        with self.assertRaisesRegex(ValidationError, "physics.boundary.left.temperature.*needs generated geometry"):
            HeatDSL.model_validate(raw)
