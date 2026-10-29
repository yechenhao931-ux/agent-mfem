"""NAFEMS T3 oracle, LaTeX case semantics and errors a final-only score can miss."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from agent_mfem.accuracy import AccuracyPolicy,constrain_policy
from agent_mfem.dsl import HeatDSL
from scripts.case119_reference import temperatures
from scripts.verify_case119 import CASE,POINTS,check_semantics,check_run,initial_dsl


class TimeFormulaCaseTests(unittest.TestCase):
    def test_case_keeps_discretization_choices_and_refinement_permission(self):
        self.assertTrue(check_semantics(initial_dsl())['passed'])
        prompt = (CASE/'prompt.txt').read_text()
        self.assertIn(r'\frac{\pi t}{40}',prompt)
        policy = constrain_policy(AccuracyPolicy(),prompt)
        self.assertTrue(policy.allow_mesh_refinement)
        self.assertTrue(policy.allow_order_increase)

    def test_official_point_series_truncation_and_interior_peak(self):
        value = temperatures([[.08,.005,.005]])[0]
        self.assertAlmostEqual(value,36.603115918122356,places=8)
        self.assertLess(abs(value-36.60),.01)
        base = temperatures(POINTS)
        self.assertLess(np.max(np.abs(base-temperatures(POINTS,terms=4096))),1e-4)
        self.assertGreater(np.max(base),100*np.sin(np.pi*32/40)+1)

    def test_initial_boundary_history_and_transverse_invariance(self):
        p = [[.037,0,0],[.037,.005,.005],[.037,.01,.01]]
        np.testing.assert_array_equal(temperatures(p,0),np.zeros(3))
        for t in (1,8,20,32):
            boundary = temperatures([[0,.005,.005],[.1,.005,.005]],t)
            np.testing.assert_allclose(boundary,[0,100*np.sin(np.pi*t/40)],atol=1e-10)
            self.assertLess(np.ptp(temperatures(p,t)),1e-12)

    def test_oracle_rejects_invalid_samples_and_time(self):
        for points,t in (([[.2,0,0]],32),([[0,0]],32),([[0,0,0]],-1),([[float('nan'),0,0]],32)):
            with self.subTest(points=points,t=t),self.assertRaises(ValueError):
                temperatures(points,t)

    def test_semantic_check_rejects_plausible_but_wrong_models(self):
        def constant(raw): raw['physics']['boundary']['right']['temperature'] = 100*np.sin(np.pi*32/40)
        def phase(raw): raw['physics']['boundary']['right']['temperature']['expression'] = '100*sin(pi*t/32)'
        def geometry(raw): raw['domain']['size'][0] = 1.
        def side(raw): raw['physics']['boundary']['top'] = {'type':'dirichlet','temperature':0}
        def timestep(raw): raw['numerics']['time']['dt'] = 1.
        def output(raw): raw['output']['save_every'] = None
        for mutation,key in ((constant,'right_formula'),(phase,'right_formula'),(geometry,'geometry'),
                             (side,'insulated_sides'),(timestep,'time'),(output,'save_interval')):
            with self.subTest(mutation=mutation.__name__):
                raw = initial_dsl().normalized()
                mutation(raw)
                result = check_semantics(HeatDSL.model_validate(raw))
                self.assertFalse(result['passed'])
                self.assertFalse(result['checks'][key])

    def test_saved_run_rejects_wrong_time_before_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'healed.json').write_text(initial_dsl().model_dump_json())
            with patch('scripts.verify_case119._find_pair',return_value=(folder/'x.mesh',folder/'x.gf')), \
                 patch('scripts.verify_case119._read_meta',return_value={'problem':'transient_heat','t_end':'20'}), \
                 patch('scripts.verify_case119.sample') as probe:
                with self.assertRaisesRegex(ValueError,'32 s'):
                    check_run(folder)
                probe.assert_not_called()


if __name__=='__main__':
    unittest.main()
