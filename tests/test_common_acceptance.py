"""Common grading, honest missing evidence, and real MFEM layout equivalence."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem import benchmark_acceptance as acceptance
from agent_mfem.acceptance_artifacts import local_file, read_series, read_vtu, sample_vtu
from agent_mfem.dsl import HeatDSL
from agent_mfem.runner import is_built, mfem_dir, probe_dsl

ROOT = Path(__file__).resolve().parents[1]


def vtu(path, *, values='0 1 2 1', cell_type=9):
    path.write_text(f'''<VTKFile type="UnstructuredGrid"><UnstructuredGrid>
<Piece NumberOfPoints="4" NumberOfCells="1">
<Points><DataArray NumberOfComponents="3" format="ascii">0 0 0 1 0 0 1 1 0 0 1 0</DataArray></Points>
<Cells><DataArray Name="connectivity" format="ascii">0 1 2 3</DataArray>
<DataArray Name="offsets" format="ascii">4</DataArray><DataArray Name="types" format="ascii">{cell_type}</DataArray></Cells>
<PointData><DataArray Name="temperature" format="ascii">{values}</DataArray></PointData>
</Piece></UnstructuredGrid></VTKFile>''')


class CommonProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ('s.mesh', 's.gf', 'main.cpp'):
            (self.root/name).write_text('fixture')
        vtu(self.root/'s.vtu')
        (self.root/'s.pvd').write_text('<VTKFile type="Collection"><Collection>'
                                     '<DataSet timestep="0" file="s.vtu"/></Collection></VTKFile>')
        self.contract = acceptance.load_contract('case113')
        self.metadata = {'problem_type':'steady', 'length_unit':'m', 'temperature_unit':'degC',
                         'mesh_file':'s.mesh', 'field_file':'s.gf', 'pvd_file':'s.pvd',
                         'model_spec':deepcopy(self.contract.expected_model)}

    def grade(self, metadata=None, execution=True, shift=0, prompt=True):
        info = {'dimension':2, 'elements':1, 'dofs':4, 'order_min':1, 'order_max':1,
                'origin':[0,0], 'size':[.6,1.], 'volume':.6}
        def probe(mesh, gf, points, **kwargs):
            return [x+y+(shift if gf.name == 's.gf' else 0) for x,y in points]
        with patch.object(acceptance, 'inspect_field', return_value=info), \
             patch.object(acceptance, 'probe_field', side_effect=probe), \
             patch.object(acceptance, 'sample_vtu', side_effect=lambda parts,pts,*args: [x+y for x,y in pts]):
            return acceptance.evaluate_submission('case113', self.root, metadata or self.metadata,
                execution, prompt_sha256=self.contract.prompt_sha256 if prompt else None)

    def test_pass_requires_execution_physics_field_output_and_input(self):
        self.assertEqual(self.grade()['overall'], 'pass')
        self.assertEqual(self.grade(execution=None)['overall'], 'incomplete')
        self.assertEqual(self.grade(prompt=False)['overall'], 'incomplete')
        result = self.grade(execution=False)
        self.assertEqual(result['overall'], 'fail')
        self.assertEqual(result['quality_status'], 'pass')

    def test_missing_declaration_is_incomplete_and_changed_physics_fails(self):
        metadata = deepcopy(self.metadata)
        metadata.pop('model_spec')
        self.assertEqual(self.grade(metadata)['overall'], 'incomplete')
        metadata['model_spec'] = deepcopy(self.contract.expected_model)
        metadata['model_spec']['material']['conductivity'] = 53
        result = self.grade(metadata)
        self.assertEqual(result['physics_status'], 'fail')
        self.assertEqual(result['numerical_status'], 'pass')
        self.assertEqual(result['overall'], 'fail')

    def test_redundant_zero_z_in_2d_is_equivalent_and_original_evidence_is_preserved(self):
        metadata=deepcopy(self.metadata)
        model=metadata['model_spec']
        model['origin'].append(0.)
        model['size'].append(0.)
        before=deepcopy(metadata)
        result=self.grade(metadata)
        self.assertEqual(result['overall'],'pass')
        self.assertEqual(result['protocol'],'mfem-common-acceptance-v1.1')
        self.assertEqual(metadata,before)
        self.assertEqual(len(result['normalizations']),2)
        origin=next(c for c in result['checks'] if c['name']=='physics.origin')
        self.assertEqual(origin['actual'],[0,0,0])

    def test_2d_coordinate_normalization_never_hides_nonzero_or_invalid_axes(self):
        for key in ('origin','size'):
            for suffix in ([.02],[1e-15],[False],['0'],[0,0]):
                with self.subTest(field=key,suffix=suffix):
                    metadata=deepcopy(self.metadata)
                    metadata['model_spec'][key].extend(suffix)
                    result=self.grade(metadata)
                    checked=next(c for c in result['checks'] if c['name']=='physics.'+key)
                    self.assertEqual(checked['status'],'fail')

    def test_coordinate_normalization_does_not_project_3d_or_hide_xy_errors(self):
        model={'dimension':3,'origin':[0,0,0],'size':[.1,.1,.02]}
        for key in ('origin','size'):
            self.assertIs(acceptance.physical_comparison_value(model,key),model[key])
        metadata=deepcopy(self.metadata)
        metadata['model_spec']['size']=[.7,1.,0.]
        result=self.grade(metadata)
        self.assertEqual(result['overall'],'fail')
        checked=next(c for c in result['checks'] if c['name']=='physics.size')
        self.assertEqual(checked['status'],'fail')

    def test_internal_ZZ_does_not_change_external_accuracy(self):
        self.metadata['accuracy'] = {'status':'needs_refinement', 'relative_indicator':.99}
        self.assertEqual(self.grade()['overall'], 'pass')
        result = self.grade(shift=10)
        self.assertEqual(result['numerical_status'], 'fail')

    def test_kelvin_conversion_is_identical_for_both_formats(self):
        self.metadata['temperature_unit'] = 'K'
        self.assertEqual(self.grade(shift=273.15)['overall'], 'pass')
        self.metadata['length_unit'] = 'mm'
        self.assertEqual(self.grade(shift=273.15)['overall'], 'fail')

    def test_reference_or_prompt_changes_cannot_silently_pass(self):
        with patch.object(acceptance, 'verify_reference', side_effect=RuntimeError('checksum changed')):
            self.assertEqual(self.grade()['overall'], 'error')
        self.contract.prompt_sha256 = 'changed'
        self.assertEqual(self.grade()['overall'], 'fail')

    def test_missing_pvd_or_native_source_is_failure_not_success(self):
        (self.root/'s.pvd').unlink()
        self.assertEqual(self.grade()['output_status'], 'fail')
        (self.root/'main.cpp').unlink()
        self.assertEqual(self.grade()['artifacts_status'], 'fail')

    def test_time_formula_accepts_equivalent_expression_and_rejects_wrong_one(self):
        expected = {'type':'expression', 'expression':'100*sin(pi*t/40)'}
        self.assertTrue(acceptance.equivalent({'type':'expression','expression':'100*sin(t*pi/40)'},expected,32))
        self.assertFalse(acceptance.equivalent({'type':'expression','expression':'100*sin(t/40)'},expected,32))

    def test_artifact_escape_symlink_and_nonfinite_vtu_rejected(self):
        for name in ('/tmp/x', '../outside'):
            with self.assertRaises(ValueError): local_file(self.root,name)
        with tempfile.NamedTemporaryFile() as outside:
            (self.root/'escape.gf').symlink_to(outside.name)
            with self.assertRaises(ValueError): local_file(self.root,'escape.gf')
        vtu(self.root/'s.vtu',values='0 nan 2 1')
        with self.assertRaisesRegex(ValueError,'nonfinite'): read_vtu(self.root/'s.vtu')
        self.assertEqual(self.grade()['overall'],'fail')

    def test_unregistered_case_is_incomplete_and_never_reads_candidate(self):
        with patch.object(acceptance,'adapt_run') as adapter:
            result=acceptance.evaluate_run('case99999',self.root,'codex')
        adapter.assert_not_called()
        self.assertEqual(result['overall'],'incomplete')

    def test_case118_flexible_timestep_cadence_and_early_field_check(self):
        contract = acceptance.load_contract('case118')
        points = acceptance.sample_points(contract)
        self.assertEqual(len(set(points)), 9**3 + 26)
        self.assertIn((.06, .04, .02), points)
        self.assertIn((0., .02, .01), points)
        model = deepcopy(contract.expected_model)
        model['time'].update(dt=.25, scheme='backward_euler')
        meta = dict(self.metadata, problem_type='transient', model_spec=model, final_time=120.)
        temps = {t: acceptance.analytic_values('case118', points, t) for t in contract.sampled_times_s}
        def grade(stamps, early_shift=0.):
            def sample(parts, *_):
                t = parts[0]
                return [x + (early_shift if t == 1 else 0.) for x in temps[t]]
            info = dict(dimension=3, origin=model['origin'], size=model['size'], volume=.06*.04*.02)
            with patch.object(acceptance, 'inspect_field', return_value=info), \
                 patch.object(acceptance, 'probe_field', return_value=temps[120]), \
                 patch.object(acceptance, 'sample_vtu', side_effect=sample), \
                 patch.object(acceptance, 'read_series', return_value=[(s, [s]) for s in stamps]):
                return acceptance.evaluate_submission('case118', self.root, meta, True,
                                                      prompt_sha256=contract.prompt_sha256)
        # Extra non-integer output times and a different solver step are legal.
        stamps = [i/2 for i in range(241)]
        self.assertEqual(grade(stamps)['overall'], 'pass')
        # Missing a non-observation frame matters only when the gap exceeds one second.
        result = grade([t for t in range(121) if t != 7], early_shift=1.)
        self.assertEqual({c['name'] for c in result['checks'] if c['status'] != 'pass'},
                         {'output.series', 'field.time_1s'})

    def test_inconsistent_contract_cannot_be_loaded(self):
        from pydantic import ValidationError
        raw=acceptance.load_contract('case119').model_dump()
        raw['final_time_s']=31
        with self.assertRaises(ValidationError): acceptance.BenchmarkContract.model_validate(raw)
        raw=acceptance.load_contract('case113').model_dump()
        raw['probe_per_axis']=40
        with self.assertRaises(ValidationError): acceptance.BenchmarkContract.model_validate(raw)


@unittest.skipUnless(is_built(mfem_dir()), 'MFEM not built')
class NativeSamplingTests(unittest.TestCase):
    def test_vtu_is_sampled_using_its_connectivity_at_fixed_physical_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'field.vtu'
            vtu(path)
            values=sample_vtu([path],[(.25,.25),(.6,.1)],2)
            for a,b in zip(values,(.5,.7)):
                self.assertAlmostEqual(a,b,places=12)

    def test_same_real_solve_grades_identically_through_three_layouts(self):
        # One actual solve, no NL/API calls. Different paths and output names
        # must not change the numerical samples or the acceptance decision.
        dsl=HeatDSL.model_validate_json((ROOT/'examples/transient_heat_time_boundary_3d.json').read_text())
        contract=acceptance.load_contract('case119')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            repeat=root/'repeat/run01'
            report=probe_dsl(dsl,repeat,name='candidate',dump_solution=True,timeout=120)
            self.assertTrue(report.ok,report.stderr)
            raw=dsl.normalized()
            (repeat/'healed.json').write_text(json.dumps(raw))
            saved={'status':'done','solver_ok':True,'solver_phase':'done'}
            (repeat.parent/'summary.json').write_text(json.dumps([saved]))
            results=[acceptance.evaluate_run('case119',repeat,'repeat',saved=saved,
                                            prompt_sha256=contract.prompt_sha256)]
            for layout in ('codex','agent'):
                run=root/layout
                work=run/'work'
                shutil.copytree(repeat,work)
                (work/'prompt.txt').write_bytes((ROOT/'case/case119/prompt.txt').read_bytes())
                (run/'execution.json').write_text(json.dumps({'returncode':0,'timed_out':False}))
                if layout=='codex':
                    output=work/'output'; output.mkdir()
                    for suffix in ('mesh','gf'):
                        shutil.move(work/f'{dsl.output.name}.{suffix}',output/f'solution.{suffix}')
                    metadata={'problem_type':'transient','temperature_unit':'degC','length_unit':'m',
                        'mesh_file':'output/solution.mesh','field_file':'output/solution.gf',
                        'pvd_file':f'{dsl.output.name}/{dsl.output.name}.pvd','final_time':32.,
                        'model_spec':acceptance.model_from_dsl(raw)}
                    (output/'metadata.json').write_text(json.dumps(metadata))
                else:
                    (work/'final_dsl.json').write_text(json.dumps(raw))
                    (run/'agent_result.json').write_text(json.dumps({'status':'done','temperature_unit':'degC',
                        'mesh_file':f'{dsl.output.name}.mesh','field_file':f'{dsl.output.name}.gf',
                        'accuracy':{'status':'needs_refinement','relative_indicator':.5}}))
                results.append(acceptance.evaluate_run('case119',run,layout))
            self.assertEqual([r['overall'] for r in results],['pass']*3)
            self.assertEqual(results[0]['field_metrics'],results[1]['field_metrics'])
            self.assertEqual(results[0]['field_metrics'],results[2]['field_metrics'])
            names=lambda r:[(c['name'],c['status']) for c in r['checks']]
            self.assertEqual(names(results[0]),names(results[1]))
            self.assertEqual(names(results[0]),names(results[2]))
            # Copy the final frame into an earlier timestamp: final GF remains
            # correct, but the intermediate-temperature oracle must reject it.
            pvd=repeat/f'{dsl.output.name}/{dsl.output.name}.pvd'
            import xml.etree.ElementTree as ET
            tree=ET.parse(pvd)
            frames=tree.getroot().findall('./Collection/DataSet')
            final=frames[-1].attrib['file']
            for item in frames:
                if float(item.attrib['timestep'])==1:
                    item.set('file',final)
            tree.write(pvd)
            bad=acceptance.evaluate_run('case119',repeat,'repeat',saved=saved,
                                        prompt_sha256=contract.prompt_sha256)
            self.assertEqual(next(c for c in bad['checks'] if c['name']=='field.final')['status'],'pass')
            self.assertEqual(next(c for c in bad['checks'] if c['name']=='field.time_1s')['status'],'fail')
            self.assertEqual(bad['overall'],'fail')


if __name__=='__main__':
    unittest.main()
