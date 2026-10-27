import unittest

import numpy as np

from agent_mfem.dsl.sanity import sanity_check
from scripts.verify_case115 import (VARIANTS, field_check, frozen_problem, initial_dsl,
                                    matrices, sample_reference, solve_reference, variant_dsl)


class Case115Tests(unittest.TestCase):
    def test_units_boundary_conditions_and_visible_warning(self):
        dsl = initial_dsl()
        self.assertEqual(dsl.problem.type, "steady_heat")
        self.assertEqual(dsl.domain.size, [.1, 1e-5])
        self.assertEqual(dsl.physics.material.conductivity, 200)
        self.assertEqual(dsl.physics.source.value, 0)
        self.assertEqual(dsl.physics.boundary["left"].temperature, 100)
        self.assertEqual(dsl.physics.boundary["right"].temperature, 20)
        self.assertEqual(dsl.physics.boundary["top"].h, 10)
        self.assertEqual(dsl.physics.boundary["top"].t_inf, 20)
        self.assertEqual(dsl.physics.boundary["bottom"].flux, 0)
        issues = sanity_check(dsl).issues
        self.assertFalse(any(i.level == "error" for i in issues))
        self.assertTrue(any(i.code == "mesh_anisotropy_high" for i in issues))

    def test_variants_only_change_solver_and_mesh_density(self):
        baseline = initial_dsl()
        for _, method, iterations, resolution in VARIANTS:
            dsl = variant_dsl(method, iterations, resolution)
            self.assertEqual(frozen_problem(dsl), frozen_problem(baseline))
            self.assertEqual(dsl.numerics.solver.tol, 1e-8)
            self.assertEqual(dsl.numerics.solver.preconditioner, "jacobi")
            self.assertLessEqual(iterations, 5000)
        changed = initial_dsl()
        changed.physics.material.conductivity = 20
        self.assertNotEqual(frozen_problem(changed), frozen_problem(baseline))

    def test_mass_integrates_constant_and_diffusion_annihilates_it(self):
        m, k = matrices(8, .1)
        ones = np.ones(9)
        self.assertAlmostEqual(float(ones @ m @ ones), .1)
        np.testing.assert_allclose(k @ ones, 0, atol=1e-12)

    def test_independent_solver_reproduces_linear_insulated_solution(self):
        values, info = solve_reference(40, 1, h=0)
        points = [[.0123, 2e-6], [.057, 7e-6], [.099, 4e-6]]
        expected = [100-800*x for x, _ in points]
        np.testing.assert_allclose(sample_reference(values, points), expected, rtol=0, atol=1e-4)
        self.assertLessEqual(info["free_system_relative_residual"], 1e-10)

    def test_fixed_absolute_error_gate(self):
        self.assertTrue(field_check([20.1, 99.9], [20., 100.])["passed"])
        self.assertFalse(field_check([20., 100.5], [20., 100.])["passed"])
        self.assertFalse(field_check([float("nan")], [20.])["passed"])
        self.assertAlmostEqual(field_check([20.2], [20.])["relative_to_80K"], .2/80)


if __name__ == "__main__":
    unittest.main()
