"""Reference file integrity, timestamp, analytical checks and read-only CLI."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import prepare_references as refs


class ReferenceBundleTests(unittest.TestCase):
    def bundle(self,folder):
        (folder/'ref.gf').write_text('field placeholder')
        (folder/'ref.mesh').write_text('mesh placeholder')
        (folder/'ref.meta').write_text('problem=transient_heat\nt_end=10\n')
        info = {'schema_version':1,'case':'case117','problem':'transient_heat','t_end_s':10.,
                'files':{n:{'sha256':refs.digest(folder/n),'bytes':(folder/n).stat().st_size} for n in refs.FILES}}
        (folder/'reference.json').write_text(json.dumps(info))
        return {'t_end':10.,'points':[[0,0,0],[1,1,1]],'limit_K':.1,
                'temperatures':lambda p,t:[20.,22.]}

    def test_complete_bundle_check_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spec = self.bundle(folder)
            original = {p.name:p.read_bytes() for p in folder.iterdir()}
            with patch.object(refs,'probe_field',return_value=[20.,22.]) as probe:
                result = refs.check(folder,117,spec)
            self.assertTrue(result['passed'])
            self.assertEqual(result['max_K'],0)
            probe.assert_called_once()
            self.assertEqual(original,{p.name:p.read_bytes() for p in folder.iterdir()})

    def test_missing_mismatched_and_corrupt_bundle_rejected_before_probe(self):
        for action,pattern in (
            (lambda p:(p/'ref.mesh').unlink(),'missing/empty ref.mesh'),
            (lambda p:(p/'ref.meta').write_text('problem=transient_heat\nt_end=120\n'),'t_end=10'),
            (lambda p:(p/'ref.gf').write_text('changed field'),'checksum/size mismatch'),
            (lambda p:(p/'reference.json').unlink(),'missing reference.json'),
            (lambda p:(p/'reference.json').write_text('[]'),'invalid manifest'),
        ):
            with self.subTest(pattern=pattern), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                spec = self.bundle(folder)
                action(folder)
                with patch.object(refs,'probe_field') as probe:
                    with self.assertRaisesRegex(ValueError,pattern):
                        refs.check(folder,117,spec)
                probe.assert_not_called()

    def test_matching_checksums_do_not_replace_analytic_validation(self):
        for values,pattern in (([20.,24.],'analytic reference error'),([None,22.],'missing/nonfinite'),
                               ([float('nan'),22.],'missing/nonfinite')):
            with self.subTest(values=values),tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                spec = self.bundle(folder)
                with patch.object(refs,'probe_field',return_value=values):
                    with self.assertRaisesRegex(ValueError,pattern):
                        refs.check(folder,117,spec)

    def test_check_only_never_rebuilds(self):
        with patch('sys.argv',['prepare_references.py','--case','118','--check-only']), \
                patch.object(refs,'specification',return_value={}), \
                patch.object(refs,'check',return_value={'max_K':0.,'samples':10}) as check, \
                patch.object(refs,'prepare') as build, redirect_stdout(io.StringIO()):
            self.assertEqual(refs.main(),0)
        check.assert_called_once()
        build.assert_not_called()

    def test_failed_validation_does_not_overwrite_existing_bundle(self):
        with patch.object(refs,'specification',return_value={}), \
                patch.object(refs,'check',side_effect=ValueError('invalid reference')), \
                patch.object(refs.shutil,'copy2') as copy:
            with self.assertRaisesRegex(ValueError,'invalid reference'):
                refs.install_reference(118,Path('candidate'),.0003,.00004,True)
        copy.assert_not_called()

    def test_full_verifiers_also_install_manifest(self):
        from scripts import verify_case117,verify_case118,verify_case119
        for number,module in ((117,verify_case117),(118,verify_case118),(119,verify_case119)):
            base={'export_error':{'max_K':.07},'error':{'max_K':.0003},'ascii_series':True}
            fine={'export_error':{'max_K':.02},'error':{'max_K':.00004},'ascii_series':True}
            result={'passed':True,'checks':{},'reference':base,'reference_fine':fine,
                    'references':{'reference':base,'reference_fine':fine}}
            with self.subTest(case=number),tempfile.TemporaryDirectory() as tmp:
                with patch('sys.argv',[f'verify_case{number}.py']),patch.object(module,'ROOT',Path(tmp)), \
                        patch.object(module,'verify',return_value=result), \
                        patch.object(refs,'install_reference') as install,redirect_stdout(io.StringIO()):
                    self.assertEqual(module.main(),0)
                self.assertEqual(install.call_count,1)
                self.assertEqual(install.call_args.args[0],number)
            self.assertEqual(install.call_args.args[1].name,'reference_fine')


if __name__=='__main__':
    unittest.main()
