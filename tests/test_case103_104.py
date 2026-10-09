"""Independent physics identities and adaptive permissions for new cases."""
import json
from pathlib import Path
import unittest

from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from agent_mfem.dsl import HeatDSL, render
from scripts.verify_case103_104 import (EXAMPLES, cooling_temperature,
                                       layer_flux, layer_temperature)

ROOT = Path(__file__).resolve().parents[1]


class AdditionalHeatCasesTests(unittest.TestCase):
    def test_examples_validate_and_render(self):
        for case, filename in EXAMPLES.items():
            dsl = HeatDSL.from_dict(json.loads((ROOT/"examples"/filename).read_text()))
            self.assertIn("ZienkiewiczZhuEstimator", render(dsl, estimate_error=True).code)
            prompt = (ROOT/f"case/case{case}/prompt.txt").read_text()
            policy = constrain_policy(AccuracyPolicy(), prompt)
            self.assertTrue(policy.allow_mesh_refinement)
            self.assertTrue(policy.allow_order_increase)

    def test_layer_boundary_interface_and_energy_balance(self):
        self.assertAlmostEqual(layer_temperature(0, .05), 100)
        self.assertAlmostEqual(layer_flux(.2), 25*(layer_temperature(.2, .05)-20))
        self.assertAlmostEqual(layer_flux(.2)-layer_flux(0), 1e5*.08)
        self.assertAlmostEqual(layer_temperature(.08-1e-9, .05),
                               layer_temperature(.08+1e-9, .05), places=5)
        for x, k, q in ((.04, 10, 1e5), (.14, 50, 0)):
            eps = 1e-4
            f = lambda xx: layer_temperature(xx, .05)
            self.assertAlmostEqual(-k*(f(x+eps)-f(x-eps))/(2*eps), layer_flux(x), places=6)
            self.assertAlmostEqual(-k*(f(x+eps)-2*f(x)+f(x-eps))/eps**2, q, delta=.001)
        self.assertAlmostEqual(layer_temperature(.14, .01), layer_temperature(.14, .09))

    def test_cooling_boundaries_symmetry_decay_and_series_tail(self):
        for point in ((0, .05), (.2, .05), (.1, 0), (.1, .1)):
            self.assertAlmostEqual(cooling_temperature(*point), 20)
        self.assertAlmostEqual(cooling_temperature(.03, .02), cooling_temperature(.17, .08))
        self.assertGreater(cooling_temperature(.1, .05, 50), cooling_temperature(.1, .05, 100))
        self.assertGreater(cooling_temperature(.1, .05), cooling_temperature(.1, .02))
        self.assertGreater(cooling_temperature(.1, .05), cooling_temperature(.03, .05))
        for x, y in ((.03, .02), (.1, .05), (.15, .075)):
            self.assertAlmostEqual(cooling_temperature(x,y,terms=20),
                                   cooling_temperature(x,y,terms=40), places=12)

    def test_cooling_satisfies_heat_equation_at_positive_time(self):
        x, y, t, dx, dt = .07, .04, 100, 1e-5, .01
        f = cooling_temperature
        derivative = (f(x,y,t+dt)-f(x,y,t-dt))/(2*dt)
        laplacian = (f(x+dx,y,t)+f(x-dx,y,t)+f(x,y+dx,t)+f(x,y-dx,t)-4*f(x,y,t))/dx**2
        self.assertAlmostEqual(derivative, 50/(7850*460)*laplacian, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
