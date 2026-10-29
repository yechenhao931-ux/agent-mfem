"""Robin roots, PDE/BC identities, energy law and cuboid fixture semantics."""
import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss

from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from scripts.case118_reference import (ALPHA, AMBIENT, BI, H, HALF, K, LENGTHS,
                                       RHO_CP, modes, outward_power, stored_energy, temperatures)
from scripts.verify_case118 import CASE, audit_code, initial_dsl


class ConvectiveCuboidTests(unittest.TestCase):
    def test_fixture_six_faces_and_permissions(self):
        dsl = initial_dsl()
        self.assertEqual(dsl.domain.size,list(LENGTHS))
        self.assertEqual(dsl.physics.initial_temperature,100)
        for a,faces in enumerate((('left','right'),('front','back'),('bottom','top'))):
            for f in faces:
                bc = dsl.physics.boundary[f]
                self.assertEqual(bc.type,'convection')
                self.assertEqual(bc.h,H[a])
                self.assertEqual(bc.t_inf,AMBIENT)
        policy = constrain_policy(AccuracyPolicy(),(CASE/'prompt.txt').read_text())
        self.assertTrue(policy.allow_mesh_refinement)
        self.assertTrue(policy.allow_order_increase)
        code = audit_code(dsl)
        self.assertIn('CASE118_ENERGY',code)
        self.assertIn('audit_loss+=dt*audit_sink.Sum()',code)
        self.assertIn('CASE118_STEP_BALANCE',code)

    def test_roots_and_series_truncation(self):
        for axis in range(3):
            roots,_ = modes(axis)
            self.assertLess(np.max(np.abs(roots*np.tan(roots)-BI[axis])),1e-8)
            self.assertTrue(np.all(roots>np.arange(64)*np.pi))
            self.assertTrue(np.all(roots<(np.arange(64)+.5)*np.pi))
        p = [[0,0,0],[.03,.02,.01],[.0003,.013,.0197]]
        np.testing.assert_allclose(temperatures(p,1,32),temperatures(p,1,64),rtol=0,atol=1e-8)

    def test_heat_equation(self):
        p = np.array([.008,.013,.006])
        h,dt,t = 1e-5,.001,10.
        center = temperatures([p],t)[0]
        laplacian = sum(temperatures([p+np.eye(3)[a]*h],t)[0]
                        +temperatures([p-np.eye(3)[a]*h],t)[0]-2*center for a in range(3))/h**2
        derivative = (temperatures([p],t+dt)[0]-temperatures([p],t-dt)[0])/(2*dt)
        self.assertAlmostEqual(derivative,ALPHA*laplacian,delta=1e-5)

    def test_robin_conditions_on_all_six_faces(self):
        eps,t = 1e-6,10.
        for a in range(3):
            for side in (0,1):
                p = HALF.copy()
                p[a] = LENGTHS[a]*side
                # Inward distance has positive gradient on either cooled face.
                direction = np.eye(3)[a]*(1 if side==0 else -1)
                values = temperatures([p,p+eps*direction,p+2*eps*direction],t)
                inward_derivative = (-3*values[0]+4*values[1]-values[2])/(2*eps)
                self.assertAlmostEqual(K*inward_derivative,H[a]*(values[0]-AMBIENT),delta=.02)

    def test_symmetry_initial_limit_and_three_dimensional_decay(self):
        p = np.array([[.003,.012,.007],[.03,.02,.01]])
        np.testing.assert_allclose(temperatures(p),temperatures(np.array(LENGTHS)-p),rtol=0,atol=1e-11)
        self.assertEqual(temperatures([HALF],0)[0],100)
        self.assertAlmostEqual(temperatures([HALF],.1,terms=128)[0],100,places=9)
        center = temperatures([HALF])[0]
        for a in range(3):
            face = HALF.copy(); face[a] = 0
            self.assertGreater(center-temperatures([face])[0],.1)
        self.assertTrue(np.all(temperatures(p,10)>temperatures(p,120)))
        with self.assertRaises(ValueError):
            temperatures(p,-1)

    def test_analytic_energy_loss_and_volume_integral(self):
        t,dt = 10.,.001
        derivative = (stored_energy(t+dt)-stored_energy(t-dt))/(2*dt)
        self.assertAlmostEqual(-derivative,outward_power(t),delta=1e-5)
        nodes,weights = leggauss(20)
        axes = [(nodes+1)*L/2 for L in LENGTHS]
        p = [[x,y,z] for x in axes[0] for y in axes[1] for z in axes[2]]
        field = (temperatures(p,t)-AMBIENT).reshape(20,20,20)
        integral = np.einsum('i,j,k,ijk->',weights,weights,weights,field)*np.prod(LENGTHS)/8
        self.assertAlmostEqual(RHO_CP*integral,stored_energy(t),delta=1e-7)
        self.assertGreater(stored_energy(t),stored_energy(120))


if __name__=='__main__':
    unittest.main()
