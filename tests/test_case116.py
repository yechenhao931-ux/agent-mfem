"""Slab analytic identities and transient maximum-principle regression."""
import unittest

from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL, render
from scripts.verify_case116 import initial_dsl, temperature


class SlabQuenchTests(unittest.TestCase):
    def test_fixture_validates_and_renders(self):
        dsl = initial_dsl()
        self.assertEqual(dsl.problem.type, "transient_heat")
        self.assertEqual(dsl.physics.boundary["bottom"].flux, 0)
        self.assertIn("Backward Euler", render(dsl, dump_solution=True).code)

    def test_boundary_symmetry_series_and_decay(self):
        for t in (1., 4., 10., 20., 40., 60.):
            self.assertAlmostEqual(temperature(0, t), 20)
            self.assertAlmostEqual(temperature(.02, t), 20)
            for x in (.001, .004, .01):
                self.assertAlmostEqual(temperature(x, t), temperature(.02-x, t))
                self.assertAlmostEqual(temperature(x, t, 32), temperature(x, t, 128), places=11)
                self.assertGreater(temperature(x, t), temperature(x, t+1))
        with self.assertRaises(ValueError):
            temperature(.01, 0)

    def test_series_heat_equation_and_short_time_initial_limit(self):
        x, t, dx, dt = .004, 4., 1e-6, .001
        derivative = (temperature(x, t+dt)-temperature(x, t-dt))/(2*dt)
        laplacian = (temperature(x+dx, t)-2*temperature(x, t)+temperature(x-dx, t))/dx**2
        self.assertAlmostEqual(derivative, 1e-6*laplacian, delta=1e-6)
        self.assertAlmostEqual(temperature(.01, .1), 100, places=8)

    def test_transient_initial_temperature_included_in_bounds(self):
        dsl = initial_dsl()
        diag = {"converged": True, "nonfinite_nodes": 0, "T_min": 20., "T_max": 99.}
        result = phys_check(diag, dsl)
        self.assertTrue(result.ok)
        self.assertEqual(result.expected_bounds, (20., 100.))
        self.assertFalse(phys_check({**diag, "T_max": 105.}, dsl).ok)
        self.assertFalse(phys_check({**diag, "T_min": 15.}, dsl).ok)
        # Warming is the symmetric case: cold initial state is also admissible.
        raw = dsl.normalized()
        raw["physics"]["initial_temperature"] = 0
        self.assertTrue(phys_check({**diag, "T_min": 1., "T_max": 20.}, HeatDSL.model_validate(raw)).ok)

    def test_steady_and_heat_input_bounds_not_changed(self):
        raw = initial_dsl().normalized()
        diag = {"converged": True, "T_min": 20., "T_max": 90.}
        raw["problem"]["type"] = "steady_heat"
        raw["numerics"].pop("time")
        steady = phys_check(diag, HeatDSL.model_validate(raw))
        self.assertEqual(steady.expected_bounds, (20., 20.))
        self.assertFalse(steady.ok)
        raw = initial_dsl().normalized()
        raw["physics"]["source"]["value"] = 10
        self.assertIsNone(phys_check(diag, HeatDSL.model_validate(raw)).expected_bounds)
        raw["physics"]["source"]["value"] = 0
        raw["physics"]["boundary"]["top"]["flux"] = 10
        self.assertIsNone(phys_check(diag, HeatDSL.model_validate(raw)).expected_bounds)


if __name__ == "__main__":
    unittest.main()
