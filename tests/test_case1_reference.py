"""Independent PDE and boundary checks for the case1 analytical oracle."""
import unittest

from agent_mfem.benchmark_acceptance import ROOT, digest, load_contract, verify_reference
from scripts.case1_reference import CONDUCTIVITY, SOURCE, temperatures


class Case1ReferenceTests(unittest.TestCase):
    def test_dirichlet_boundaries_and_insulated_direction(self):
        self.assertEqual(temperatures([[0, 0], [0, .1]]), [100., 100.])
        self.assertEqual(temperatures([[.1, 0], [.1, .1]]), [20., 20.])
        self.assertEqual(temperatures([[.037, 0], [.037, .05], [.037, .1]]),
                         [temperatures([[.037, 0]])[0]]*3)

    def test_steady_heat_equation(self):
        h = .001
        for x in (.01, .04, .08):
            left, center, right = temperatures([[x-h, .05], [x, .05], [x+h, .05]])
            laplacian = (left-2*center+right)/h**2
            self.assertAlmostEqual(-CONDUCTIVITY*laplacian, SOURCE, delta=.001)

    def test_peak_and_reference_span(self):
        values = temperatures([[.1*i/40, .05] for i in range(41)])
        self.assertAlmostEqual(temperatures([[.04, .05]])[0], 164.)
        self.assertAlmostEqual(max(values), 164.)
        self.assertAlmostEqual(min(values), 20.)
        self.assertAlmostEqual(max(values)-min(values), 144.)

    def test_invalid_coordinates_are_rejected(self):
        for points in ([[.01]], [[.01, .02, .03]], [[float('nan'), 0]], [[0, float('inf')]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                temperatures(points)

    def test_contract_matches_public_prompt_and_frozen_reference(self):
        contract = load_contract('case1')
        self.assertIsNotNone(contract)
        self.assertEqual(contract.prompt_sha256, digest(ROOT/'case/case1/prompt.txt'))
        self.assertEqual(contract.probe_per_axis, 41)
        self.assertEqual(contract.final_max_relative_error, .02)
        self.assertEqual(contract.expected_model['source']['value'], SOURCE)
        self.assertEqual(contract.expected_model['material']['conductivity'], CONDUCTIVITY)
        self.assertEqual(contract.expected_model['size'], [.1, .1])
        verify_reference(contract)


if __name__ == '__main__':
    unittest.main()
