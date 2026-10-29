"""Independent kernel identities and the fixed physical specification."""
import unittest

import numpy as np

from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from agent_mfem.dsl import HeatDSL
from scripts.case117_reference import ALPHA, FLUX, K, POWER, temperatures, tensor_temperatures
from scripts.verify_case117 import CASE, initial_dsl, audit_code


class PartialFaceHeatTests(unittest.TestCase):
    def test_fixture_face_coordinates_and_power(self):
        dsl = initial_dsl()
        src = dsl.physics.surface_sources[0]
        self.assertEqual(dsl.domain.size, [.01,.04,.04])
        self.assertEqual(src.face,'left')
        self.assertEqual(src.center,[.002,.003])
        self.assertAlmostEqual(src.peak_flux*src.length*src.width, POWER)
        self.assertAlmostEqual(POWER,2.4)
        self.assertEqual(src.edge_smoothing,0)
        self.assertEqual(src.velocity,[0,0])
        self.assertEqual(dsl.physics.boundary['top'].temperature,20)
        self.assertEqual(dsl.physics.boundary['back'].temperature,20)
        self.assertEqual(dsl.physics.boundary['bottom'].flux,0)
        code = audit_code(dsl)
        self.assertIn('BoundaryLFIntegrator(qslit_0), mk_slit_0',code)
        self.assertIn('CASE117_POWER',code)
        self.assertIn('CASE117_ENERGY',code)
        policy = constrain_policy(AccuracyPolicy(),(CASE/'prompt.txt').read_text())
        self.assertTrue(policy.allow_mesh_refinement)
        self.assertTrue(policy.allow_order_increase)

    def test_boundary_conditions(self):
        points = [[.001,.04,.003],[.001,.003,.04],[.003,.002,.003]]
        self.assertTrue(np.allclose(temperatures(points)[:2],20,atol=1e-10))
        # Even reflection enforces the insulated y=0 and z=0 planes.
        self.assertAlmostEqual(*temperatures([[.001,.002,.003],[.001,-.002,.003]]),places=10)
        self.assertAlmostEqual(*temperatures([[.001,.002,.003],[.001,.002,-.003]]),places=10)
        self.assertAlmostEqual(*temperatures([[.009,.002,.003],[.011,.002,.003]]),places=10)
        # Check actual Neumann flux away from patch edges, not just temperatures.
        eps = 1e-5
        for y,z,flux in ((.002,.003,FLUX),(.012,.015,0)):
            t = temperatures([[x,y,z] for x in (0,eps,2*eps)],2,order=512)
            derivative = (-3*t[0]+4*t[1]-t[2])/(2*eps)
            self.assertAlmostEqual(-K*derivative,flux,delta=.1)

    def test_heat_equation(self):
        x,y,z,t,h,dt = .002,.002,.003,2.,1e-5,.001
        points = [[x,y,z],[x+h,y,z],[x-h,y,z],[x,y+h,z],[x,y-h,z],[x,y,z+h],[x,y,z-h]]
        v = temperatures(points,t)
        derivative = (temperatures(points[:1],t+dt)[0]-temperatures(points[:1],t-dt)[0])/(2*dt)
        self.assertAlmostEqual(derivative,ALPHA*(sum(v[1:])-6*v[0])/h**2,delta=1e-4)

    def test_initial_limit_and_short_time_flux_solution(self):
        self.assertEqual(temperatures([[0,0,0]],0)[0],20)
        t = .001
        exact = 20+2*FLUX/K*np.sqrt(ALPHA*t/np.pi)
        self.assertAlmostEqual(temperatures([[0,0,0]],t)[0],exact,places=10)
        with self.assertRaises(ValueError):
            temperatures([[0,0,0]],-1)

    def test_tensor_export_and_quadrature_convergence(self):
        axes = [[0,.00013,.01],[0,.00385,.00415,.04],[0,.00585,.00615,.04]]
        points = [[x,y,z] for x in axes[0] for y in axes[1] for z in axes[2]]
        expected = temperatures(points)
        np.testing.assert_allclose(tensor_temperatures(*axes).ravel(),expected,atol=1e-10,rtol=0)
        np.testing.assert_allclose(temperatures(points,order=512),expected,atol=1e-5,rtol=0)
        np.testing.assert_allclose(temperatures(points,images=5),expected,atol=1e-10,rtol=0)

    def test_temperature_is_three_dimensional_and_rises(self):
        points = [[0,0,0],[.005,0,0],[0,.01,0],[0,0,.01]]
        final = temperatures(points,10)
        self.assertTrue(np.all(final>temperatures(points,1)))
        self.assertTrue(np.all(final[0]-final[1:]>1))


if __name__=='__main__':
    unittest.main()
