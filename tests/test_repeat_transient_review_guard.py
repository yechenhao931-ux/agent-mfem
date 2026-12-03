"""Reject unsupported review before API use; retain evidence for legacy cases."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from scripts import repeat_case as repeat


class TransientReviewGuardTests(unittest.TestCase):
    def test_known_transient_rejected_before_environment_models_or_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)/'case'
            case.mkdir()
            (case/'prompt.txt').write_text('瞬态热传导')
            (case/'ref.gf').write_text('reference placeholder')
            (case/'ref.meta').write_text('problem=transient_heat\nt_end=10\n')
            stderr = io.StringIO()
            with patch('sys.argv',['repeat_case.py',str(case),'--llm-result-review','--review-allow-mesh']), \
                    patch.object(repeat,'_load_env') as env, \
                    patch.object(repeat,'_one',new_callable=AsyncMock) as run, \
                    patch.object(repeat,'mfem_dir') as mfem, redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as error:
                    asyncio.run(repeat.main())
            self.assertEqual(error.exception.code,2)
            self.assertIn('ref.meta',stderr.getvalue())
            self.assertIn('请移除此参数',stderr.getvalue())
            env.assert_not_called()
            run.assert_not_called()
            mfem.assert_not_called()

    def test_score_explains_pre_solve_halt_without_reading_GF(self):
        with patch.object(repeat,'score') as score:
            with self.assertRaisesRegex(ValueError,'求解前停止'):
                repeat._score_run(Path('case'),Path('run'),
                                  {'halt_reason':'result_review_unsupported_transient'})
        score.assert_not_called()

    def test_missing_metadata_stops_after_first_unsupported_run_and_saves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root/'case'
            case.mkdir()
            (case/'prompt.txt').write_text('瞬态热传导')
            (case/'ref.gf').write_text('legacy reference placeholder')
            row = {'status':'halt','halt_reason':'result_review_unsupported_transient',
                   'attempts':0,'parse_rounds':1,'asked':[], 'tool_calls':None,
                   'assumptions':[], 'dsl':None,'seconds':1.,'accuracy_mode':'report',
                   'accuracy':None,'result_review_enabled':True,'result_review_status':'unsupported'}
            with patch('sys.argv',['repeat_case.py',str(case),'-k','5','--llm-result-review']), \
                    patch.object(repeat,'ROOT',root),patch.object(repeat,'_load_env'), \
                    patch.object(repeat,'is_built',return_value=True), \
                    patch.object(repeat,'mfem_dir',return_value=root), \
                    patch.object(repeat,'_one_bounded',return_value=row) as run, \
                    redirect_stdout(io.StringIO()) as output:
                self.assertEqual(asyncio.run(repeat.main()),2)
            self.assertEqual(run.call_count,1)
            self.assertIn('停止剩余重复',output.getvalue())
            summary = next((root/'workspace').glob('**/summary.json'))
            rows = json.loads(summary.read_text())
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['halt_reason'],row['halt_reason'])
            self.assertIsNone(rows[0]['score'])
            self.assertTrue((summary.parent/'report.json').exists())
            self.assertFalse((summary.parent/'run02').exists())


if __name__=='__main__':
    unittest.main()
