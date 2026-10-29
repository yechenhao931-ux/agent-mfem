"""Timed boundary loads: validation, tool transport, and independent real solves."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pydantic import ValidationError

from agent_mfem.agent.intent_parser import _FillSession, SetBoundaryArgs
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.probe import probe_field
from agent_mfem.runner import is_built, mfem_dir, probe_dsl
from scripts.verify_time_boundary_loads import model, robin_reference, verification_cases


class BoundaryLoadValidationTests(unittest.TestCase):
    def test_profiles_roundtrip_and_steady_rejected(self):
        raw = model()
        raw['physics']['boundary'] = {
            'left': {'type': 'neumann', 'flux': {'expression': '-(2+4*t)'}},
            'right': {'type': 'convection', 'h': {'expression': '2+sin(t)'},
                      't_inf': {'expression': '20+3*t'}}}
        dsl = HeatDSL.model_validate(raw)
        self.assertEqual(HeatDSL.model_validate_json(dsl.model_dump_json()), dsl)
        raw['problem']['type'] = 'steady_heat'
        with self.assertRaisesRegex(ValidationError, 'requires transient_heat'):
            HeatDSL.model_validate(raw)

    def test_positive_h_over_entire_horizon_and_finite_products(self):
        raw = model()
        for h, ambient in (({'expression': '1-4*t'}, 0), ({'expression': '3-10*t'}, 0),
                           (0, 20), ({'expression': '1e308'}, 10),
                           ({'expression': '1/(t-.2)'}, 20)):
            with self.subTest(h=h, ambient=ambient):
                raw['physics']['boundary'] = {'left': {'type': 'convection', 'h': h, 't_inf': ambient}}
                with self.assertRaises(ValidationError):
                    HeatDSL.model_validate(raw)

    def test_tool_snapshots_store_all_profiles_as_JSON(self):
        session = _FillSession(lambda _: '')
        for args in ({'face': 'left', 'type': 'neumann', 'flux': {'expression': '-(2+4*t)'}},
                     {'face': 'right', 'type': 'convection', 'h': {'expression': '2+sin(t)'},
                      't_inf': {'expression': '20+3*t'}}):
            self.assertIn('已设置边界', session.set_boundary(args))
        saved = json.loads(json.dumps(session.state))['physics']['boundary']
        self.assertEqual(saved['left']['flux']['expression'], '-(2+4*t)')
        self.assertEqual(saved['right']['h']['expression'], '2+sin(t)')
        self.assertEqual(saved['right']['t_inf']['expression'], '20+3*t')
        for h in (0, -1):
            with self.assertRaises(ValidationError):
                SetBoundaryArgs(face='left', type='convection', h=h, t_inf=20)

    def test_envelope_uses_ambient_history_and_handles_flux(self):
        raw = model()
        raw['numerics']['time'] = {'t_end': 32, 'dt': .1}
        raw['physics']['boundary'] = {'left': {'type': 'convection', 'h': {'expression': '2+sin(t)'},
                                             't_inf': {'expression': '100*sin(pi*t/40)'}}}
        raw['physics']['boundary']['right'] = {'type': 'neumann', 'flux': {'expression': '0*t'}}
        dsl = HeatDSL.model_validate(raw)
        check = phys_check({'converged': True, 'T_min': 20, 'T_max': 80}, dsl)
        self.assertTrue(check.ok)
        self.assertEqual(check.expected_bounds, (0., 100.))
        raw['physics']['boundary']['right']['flux']['expression'] = '-(2+4*t)'
        self.assertIsNone(phys_check({'converged': True, 'T_min': 20, 'T_max': 110},
                                    HeatDSL.model_validate(raw)).expected_bounds)

    def test_only_variable_h_requires_matrix_reassembly(self):
        raw = model()
        raw['physics']['boundary'] = {'left': {'type': 'convection', 'h': 2, 't_inf': {'expression': '20+t'}}}
        code = render(HeatDSL.model_validate(raw)).code
        self.assertNotIn('Sform.Update()', code)
        raw['physics']['boundary']['left']['h'] = {'expression': '2+t'}
        self.assertIn('Sform.Update()', render(HeatDSL.model_validate(raw)).code)


@unittest.skipUnless(is_built(mfem_dir()), 'MFEM is not built')
class BoundaryLoadRuntimeTests(unittest.TestCase):
    def test_energy_robin_matrix_and_time_lift_against_independent_references(self):
        self.assertGreater(np.max(np.abs(robin_reference()-robin_reference(True))), .5)
        for name, raw, points, kind, expected in verification_cases():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                dsl = HeatDSL.model_validate(raw)
                run = probe_dsl(dsl, folder, name='solve', dump_solution=True, estimate_error=True, timeout=60)
                self.assertTrue(run.ok, run.compile_log+run.stderr)
                self.assertTrue(run.diag['converged'])
                self.assertEqual(run.diag['nonfinite_nodes'], 0)
                self.assertTrue(phys_check(run.diag, dsl).ok)
                values = np.asarray(probe_field(folder/'time_load.mesh', folder/'time_load.gf', points))
                actual = np.mean(values) if kind == 'mean' else values
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
