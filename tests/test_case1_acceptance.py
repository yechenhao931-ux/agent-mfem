"""Case1 grading against an analytical oracle and one independent native solve.

The same manually written MFEM result is reused to test adapters, not counted as
new Agent/Codex performance evidence. No model or Agent renderer is called.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem import benchmark_acceptance as acceptance
from agent_mfem.acceptance_artifacts import sample_vtu
from agent_mfem.dsl import HeatDSL
from agent_mfem.runner import compile_cpp, is_built, mfem_dir

ROOT = Path(__file__).resolve().parents[1]
GMSH = shutil.which('gmsh')


@unittest.skipUnless(is_built(mfem_dir()) and GMSH, 'MFEM/Gmsh not available')
class Case1AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.fixture.cleanup)
        root = Path(cls.fixture.name)
        shutil.copy2(ROOT/'case/case1/reference.cpp', root/'main.cpp')
        shutil.copy2(ROOT/'case/case1/plate.geo', root/'plate.geo')
        # P2 exactly represents this quadratic solution, so a coarse independent
        # triangular mesh suffices and keeps the regression inexpensive.
        mesh = subprocess.run([GMSH, '-2', '-format', 'msh2', '-clscale', '4',
                               '-o', 'plate.msh', 'plate.geo'], cwd=root,
                              capture_output=True, text=True, timeout=30)
        if mesh.returncode:
            raise RuntimeError(mesh.stdout+mesh.stderr)
        ok, log, binary = compile_cpp(root/'main.cpp')
        if not ok:
            raise RuntimeError(log)
        solve = subprocess.run([str(binary)], cwd=root, capture_output=True,
                               text=True, timeout=60)
        if solve.returncode:
            raise RuntimeError(solve.stdout+solve.stderr)
        (root/'ref.mesh').rename(root/'candidate.mesh')
        (root/'ref.gf').rename(root/'candidate.gf')
        pvd = next(root.rglob('solution.pvd'))
        if pvd.parent != root/'candidate':
            shutil.move(str(pvd.parent), str(root/'candidate'))
        (root/'candidate/solution.pvd').rename(root/'candidate/candidate.pvd')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'submission'
        shutil.copytree(self.fixture.name, self.root)
        self.contract = acceptance.load_contract('case1')
        self.metadata = {
            'problem_type': 'steady', 'temperature_unit': 'degC', 'length_unit': 'm',
            'mesh_file': 'candidate.mesh', 'field_file': 'candidate.gf',
            'pvd_file': 'candidate/candidate.pvd',
            'model_spec': deepcopy(self.contract.expected_model),
        }

    def grade(self, metadata=None):
        return acceptance.evaluate_submission(
            'case1', self.root, metadata or self.metadata, execution=True,
            prompt_sha256=self.contract.prompt_sha256)

    @staticmethod
    def check(result, name):
        return next(c for c in result['checks'] if c['name'] == name)

    def test_independent_native_solution_passes_without_reference_gf(self):
        # The only native field read by final_field must be the submission;
        # its expected values come from the independent closed-form oracle.
        with patch.object(acceptance, 'probe_field', wraps=acceptance.probe_field) as probe:
            result = self.grade()
        self.assertEqual(result['overall'], 'pass', result['checks'])
        self.assertEqual(probe.call_count, 1)
        self.assertEqual(Path(probe.call_args.args[1]).resolve(),
                         (self.root/'candidate.gf').resolve())
        self.assertEqual(result['field_metrics']['reference_kind'], 'closed_form_temperature')
        self.assertEqual(result['field_metrics']['samples'], 41**2)
        self.assertLess(result['field_metrics']['max_K'], 1e-8)
        self.assertFalse((self.root/'ref.gf').exists())

    def test_changed_boundary_or_source_declaration_is_rejected(self):
        for key, field, value in (('boundary', 'left', {'type': 'dirichlet', 'temperature': 90}),
                                  ('source', 'value', 0)):
            with self.subTest(key=key):
                metadata = deepcopy(self.metadata)
                metadata['model_spec'][key][field] = value
                result = self.grade(metadata)
                self.assertEqual(self.check(result, 'physics.'+key)['status'], 'fail')
                self.assertEqual(result['numerical_status'], 'pass')
                self.assertEqual(result['overall'], 'fail')

    def test_wrong_length_or_temperature_units_are_rejected(self):
        for field, value in (('length_unit', 'mm'), ('temperature_unit', 'fahrenheit')):
            with self.subTest(field=field):
                metadata = deepcopy(self.metadata)
                metadata[field] = value
                result = self.grade(metadata)
                self.assertEqual(self.check(result, 'artifacts.units')['status'], 'fail')
                self.assertEqual(result['overall'], 'fail')

    def test_temperature_bias_cannot_pass_the_independent_oracle(self):
        probe = acceptance.probe_field
        def biased(mesh, field, points, **kwargs):
            return [value+10 for value in probe(mesh, field, points, **kwargs)]
        with patch.object(acceptance, 'probe_field', side_effect=biased):
            result = self.grade()
        self.assertEqual(self.check(result, 'field.final')['status'], 'fail')
        self.assertAlmostEqual(result['field_metrics']['max_K'], 10., places=7)
        self.assertEqual(result['overall'], 'fail')

    def test_corrupted_pvd_is_rejected_even_when_native_field_is_correct(self):
        (self.root/'candidate/candidate.pvd').write_text('<broken>')
        result = self.grade()
        self.assertEqual(self.check(result, 'field.final')['status'], 'pass')
        self.assertEqual(self.check(result, 'output.series')['status'], 'fail')
        self.assertEqual(result['overall'], 'fail')

    def test_missing_gf_is_incomplete_numerically_and_not_a_success(self):
        (self.root/'candidate.gf').unlink()
        result = self.grade()
        self.assertEqual(self.check(result, 'artifacts.native_field')['status'], 'fail')
        self.assertEqual(self.check(result, 'field.final')['status'], 'not_run')
        self.assertEqual(result['overall'], 'fail')

    def test_disconnected_vtk_vertices_locate_interior_and_reject_exterior(self):
        # The two triangles share physical coordinates, but not vertex IDs,
        # just as MFEM's per-element VTK export does. For (.001,.99), the
        # nearest triangle centre belongs to the other triangle. A search
        # restricted to that triangle's topological neighbours misses the point.
        part = self.root/'disconnected.vtu'
        part.write_text('''<VTKFile type="UnstructuredGrid"><UnstructuredGrid>
<Piece NumberOfPoints="6" NumberOfCells="2">
<Points><DataArray NumberOfComponents="3" format="ascii">
0 0 0 1 0 0 0 1 0 1 0 0 0 1 0 1 2 0
</DataArray></Points>
<Cells><DataArray Name="connectivity" format="ascii">0 1 2 3 5 4</DataArray>
<DataArray Name="offsets" format="ascii">3 6</DataArray>
<DataArray Name="types" format="ascii">5 5</DataArray></Cells>
<PointData><DataArray Name="temperature" format="ascii">0 1 2 1 2 5</DataArray></PointData>
</Piece></UnstructuredGrid></VTKFile>''')
        points = [(.001, .99), (.2, .2), (.7, 1.)]
        values = sample_vtu([part], points, 2)
        for point, value in zip(points, values):
            self.assertAlmostEqual(value, point[0]+2*point[1], places=12)
        # This point lies within the overall bounding box, but outside every
        # triangle, so a bounding-box-only fallback must not accept it.
        with self.assertRaisesRegex(ValueError, 'does not cover'):
            sample_vtu([part], [points[0], (.1, 1.2)], 2)

    def test_same_native_result_has_identical_grades_in_all_three_layouts(self):
        raw = json.loads((ROOT/'examples/steady_heat_2d.json').read_text())
        raw['domain']['size'] = [.1, .1]
        raw['physics']['source']['value'] = 4.e6
        raw['physics']['boundary']['right']['temperature'] = 20.
        raw['numerics']['fem']['order'] = 2
        raw['output']['name'] = 'candidate'
        dsl = HeatDSL.from_dict(raw)
        raw = dsl.normalized()
        (self.root/'healed.json').write_text(json.dumps(raw))
        saved = {'status': 'done', 'solver_ok': True, 'solver_phase': 'done'}
        results = [acceptance.evaluate_run('case1', self.root, 'repeat', saved=saved,
                                          prompt_sha256=self.contract.prompt_sha256)]
        for layout in ('agent', 'codex'):
            run = Path(self.tmp.name)/layout
            work = run/'work'
            shutil.copytree(self.root, work)
            (work/'prompt.txt').write_bytes((ROOT/'case/case1/prompt.txt').read_bytes())
            (run/'execution.json').write_text(json.dumps({'returncode': 0, 'timed_out': False}))
            if layout == 'agent':
                (work/'final_dsl.json').write_text(json.dumps(raw))
                (run/'agent_result.json').write_text(json.dumps({
                    'status': 'done', 'temperature_unit': 'degC',
                    'mesh_file': 'candidate.mesh', 'field_file': 'candidate.gf'}))
            else:
                output = work/'output'
                output.mkdir()
                (output/'metadata.json').write_text(json.dumps(self.metadata))
            results.append(acceptance.evaluate_run('case1', run, layout))
        self.assertEqual([result['overall'] for result in results], ['pass']*3)
        for result in results[1:]:
            self.assertEqual(result['field_metrics'], results[0]['field_metrics'])
            self.assertEqual([(c['name'], c['status']) for c in result['checks']],
                             [(c['name'], c['status']) for c in results[0]['checks']])


if __name__ == '__main__':
    unittest.main()
