"""Real subprocess deadlines, interruption, partial usage and stale-field guards."""
import asyncio
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

from agent_mfem.process_control import bounded_process, _live_group
from agent_mfem import process_control
from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.dsl import HeatDSL
from agent_mfem.runner import is_built, mfem_dir
from scripts import repeat_case as repeat
from scripts import repeat_case_worker as worker
from scripts import summarize_case_suite as reporting

ROOT = Path(__file__).resolve().parents[1]


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def execute(self, code, timeout=1):
        return bounded_process([sys.executable, '-c', code], self.root,
            self.root/'stdout.log', self.root/'stderr.log', timeout,
            execution_path=self.root/'execution.json', grace=.2)

    def test_synchronous_work_times_out_and_no_group_survives(self):
        result = self.execute('import time; print("started",flush=True); time.sleep(10)', .3)
        self.assertTrue(result['timed_out'])
        self.assertTrue(result['cleanup_complete'])
        self.assertEqual(_live_group(result['pgid']), [])
        self.assertIn('started', (self.root/'stdout.log').read_text())
        self.assertEqual(json.loads((self.root/'execution.json').read_text())['status'], 'timeout')

    def test_final_execution_record_is_protected_from_a_second_signal(self):
        save = process_control._save
        observed = []
        def check(path, evidence):
            if 'cleanup_complete' in evidence:
                observed.append(evidence['status'])
                self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
                os.kill(os.getpid(), signal.SIGTERM)
            save(path, evidence)
        with patch.object(process_control, '_save', side_effect=check):
            result = self.execute('pass')
        self.assertEqual(observed, ['completed'])
        self.assertTrue(result['cleanup_complete'])

    def test_signal_during_Popen_does_not_lose_the_worker_PID(self):
        popen = process_control.subprocess.Popen
        def interrupted_spawn(*args, **kwargs):
            process = popen(*args, **kwargs)
            os.kill(os.getpid(), signal.SIGTERM)
            return process
        with patch.object(process_control.subprocess, 'Popen', side_effect=interrupted_spawn):
            with self.assertRaises(KeyboardInterrupt):
                self.execute('import time; time.sleep(10)')
        result = json.loads((self.root/'execution.json').read_text())
        self.assertTrue(result['interrupted'])
        self.assertTrue(result['cleanup_complete'])
        self.assertEqual(_live_group(result['pgid']), [])

    def test_unknown_process_table_fails_closed_instead_of_reporting_cleanup(self):
        result = subprocess.CompletedProcess(['ps'], 0, stdout='', stderr='')
        with patch.object(process_control.subprocess, 'run', return_value=result):
            with self.assertRaisesRegex(RuntimeError, 'cleanup failed'):
                self.execute('pass')
        evidence = json.loads((self.root/'execution.json').read_text())
        self.assertEqual(evidence['status'], 'cleanup_failed')
        self.assertFalse(evidence['cleanup_complete'])

    def test_cleanup_cost_does_not_turn_an_on_time_run_into_timeout(self):
        terminate = process_control.terminate_group
        def slow_cleanup(process, grace):
            time.sleep(.7)
            return terminate(process, grace)
        with patch.object(process_control, 'terminate_group', side_effect=slow_cleanup):
            result = self.execute('pass', .6)
        self.assertFalse(result['timed_out'])
        self.assertLess(result['process_seconds'], .6)
        self.assertGreater(result['elapsed_seconds'], .6)
        self.assertGreater(result['cleanup_seconds'], .7)

    def test_exited_leader_does_not_leave_TERM_ignoring_child(self):
        pidfile = self.root/'child.pid'
        child = ('import os,signal,time; from pathlib import Path; '
                 f'signal.signal(signal.SIGTERM,signal.SIG_IGN); Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(10)')
        parent = ('import subprocess,sys,time; from pathlib import Path; '
                  f'subprocess.Popen([sys.executable,"-c",{child!r}]); '
                  f'path=Path({str(pidfile)!r});\nwhile not path.exists(): time.sleep(.01)')
        result = self.execute(parent, 2)
        self.assertEqual(result['returncode'], 0)
        self.assertFalse(result['timed_out'])
        self.assertTrue(pidfile.exists())
        self.assertEqual(_live_group(result['pgid']), [])
        self.assertIn('SIGKILL', result['cleanup']['signals'])

    def test_SIGTERM_of_controller_cleans_its_independent_worker_session(self):
        evidence = self.root/'execution.json'
        source = (f'import sys; sys.path.insert(0,{str(ROOT)!r}); '
                  'from agent_mfem.process_control import bounded_process; '
                  f'bounded_process([sys.executable,"-c","import time; print(123,flush=True); time.sleep(30)"],'
                  f'{str(self.root)!r},{str(self.root/"out")!r},{str(self.root/"err")!r},20,'
                  f'execution_path={str(evidence)!r})')
        parent = subprocess.Popen([sys.executable, '-c', source], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if evidence.exists() and json.loads(evidence.read_text()).get('status') == 'running':
                    break
                time.sleep(.02)
            else:
                self.fail('controller did not start worker')
            parent.send_signal(signal.SIGTERM)
            parent.wait(timeout=5)
            result = json.loads(evidence.read_text())
            self.assertEqual(result['status'], 'interrupted')
            self.assertTrue(result['cleanup_complete'])
            self.assertEqual(_live_group(result['pgid']), [])
        finally:
            if parent.poll() is None:
                os.killpg(parent.pid, signal.SIGKILL)
                parent.wait()
            if evidence.exists():
                pgid = json.loads(evidence.read_text()).get('pgid')
                if pgid:
                    try: os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError: pass

    def test_partial_usage_retains_finished_calls_and_marks_missing_tail(self):
        events = [{'event':'llm_request'}, {'event':'llm_response', 'usage':{
            'total_tokens':20,'prompt_tokens':12,'completion_tokens':8}}, {'event':'llm_request'}]
        (self.root/'llm.jsonl').write_text('\n'.join(map(json.dumps, events))+'\n{"event":')
        usage = repeat._partial_usage(self.root)
        self.assertEqual(usage['total_tokens'], 20)
        self.assertEqual(usage['usage_missing_calls'], 1)
        self.assertFalse(usage['usage_complete'])
        (self.root/'llm.jsonl').write_text(json.dumps({'event':'llm_request'}))
        self.assertIsNone(repeat._partial_usage(self.root)['total_tokens'])

    def test_stale_GF_is_never_scored_after_timeout_or_worker_failure(self):
        (self.root/'stale.gf').write_text('old field')
        for row in ({'status':'timeout'}, {'status':'interrupted'},
                    {'status':'error','halt_reason':'worker_failed_or_invalid_result'}):
            with self.subTest(row=row), patch.object(repeat, 'score') as score:
                with self.assertRaises(ValueError):
                    repeat._score_run(self.root, self.root, row)
                score.assert_not_called()

    def test_rounds_have_independent_deadlines_and_partial_usage_survives(self):
        scripts = self.root/'scripts'
        scripts.mkdir()
        (scripts/'repeat_case_worker.py').write_text('''import json,sys,time
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text()); w=Path(c['workdir'])
if c['intent']=='slow':
    events=[{'event':'llm_request'},{'event':'llm_response','usage':{'total_tokens':9}}, {'event':'llm_request'}]
    (w/'llm.jsonl').write_text('\\n'.join(map(json.dumps,events)))
    time.sleep(5)
else:
    time.sleep(.1)
    (w/'worker_result.json').write_text(json.dumps({'status':'done','seconds':.1}))
''')
        results = []
        with patch.object(repeat, 'ROOT', self.root), redirect_stdout(io.StringIO()):
            for intent in ('slow', 'fast'):
                folder = self.root/intent
                folder.mkdir()
                results.append(repeat._one_bounded(intent, folder, 1., 60., run_timeout=.6,
                                                   accuracy_policy=AccuracyPolicy(mode='report')))
        self.assertEqual([r['status'] for r in results], ['timeout','done'])
        self.assertEqual(results[0]['total_tokens'], 9)
        self.assertFalse(results[0]['usage_complete'])
        self.assertEqual(results[0]['usage_missing_calls'], 1)
        self.assertGreater(results[0]['seconds'], .6)
        self.assertLess(results[1]['seconds'], .6)

    def test_worker_reconstructs_models_and_writes_result_atomically(self):
        dsl = HeatDSL.model_validate_json((ROOT/'examples/steady_heat_nafems_t4_2d.json').read_text())
        config = {'workdir':str(self.root),'intent':'unused','temperature':1.,'timeout':2.,
                  'accuracy_policy':AccuracyPolicy(mode='report').model_dump(),
                  'initial_dsl':dsl.normalized(),'result_review_policy':None}
        path = self.root/'input.json'
        path.write_text(json.dumps(config))
        with patch.object(worker, '_one', new=AsyncMock(return_value={'status':'done'})) as one:
            asyncio.run(worker.run(path))
        self.assertIsInstance(one.call_args.kwargs['initial_dsl'], HeatDSL)
        self.assertIsInstance(one.call_args.kwargs['accuracy_policy'], AccuracyPolicy)
        self.assertEqual(json.loads((self.root/'worker_result.json').read_text()), {'status':'done'})
        self.assertFalse((self.root/'worker_result.json.tmp').exists())

    def test_job_cleanup_failure_blocks_external_checks_of_completed_rows(self):
        job = self.root/'job'
        output = job/'result'
        (output/'run01').mkdir(parents=True)
        (output/'summary.json').write_text(json.dumps([{'status':'done','dsl':{},'solver_ok':True}]))
        (job/'execution.json').write_text(json.dumps({'cleanup_complete':False,'status':'cleanup_failed'}))
        (self.root/'experiment.json').write_text(json.dumps({'entry':'nl','repeats':1,'jobs':[
            {'case':'case113','family':'test','split':'development','arm':'full','status':'running',
             'directory':str(job),'output_dir':str(output),'reference_tolerance':.02}]}))
        with patch.object(reporting, 'external_check') as grader:
            rows = reporting.collect(self.root)
        grader.assert_not_called()
        self.assertEqual(rows[0]['external_status'], 'ERROR')

    def test_repeat_main_keeps_completed_timeout_and_following_rounds(self):
        case = self.root/'case'
        case.mkdir()
        (case/'prompt.txt').write_text('test intent')
        (case/'ref.gf').write_text('test reference')
        done = {'status':'done','halt_reason':None,'attempts':0,'parse_rounds':0,'asked':[],
                'tool_calls':None,'assumptions':[],'dsl':None,'seconds':.1,'accuracy':None}
        timeout = {**done,'status':'timeout','halt_reason':'run_wall_timeout','timed_out':True,
                   'total_tokens':7,'usage_complete':False}
        score = repeat.Score(.1,.2,(0,),10,1,1,0,[0],[1])
        args = ['repeat_case.py', str(case), '-k','3','--output-dir',str(self.root/'result'),
                '--run-timeout','2']
        with patch.object(sys,'argv',args), patch.object(repeat,'_load_env'), \
                patch.object(repeat,'is_built',return_value=True), \
                patch.object(repeat,'_one_bounded',side_effect=[dict(done),timeout,dict(done)]) as run, \
                patch.object(repeat,'score',return_value=score) as grader, redirect_stdout(io.StringIO()):
            self.assertEqual(asyncio.run(repeat.main()),1)
        self.assertEqual(run.call_count,3)
        self.assertEqual(grader.call_count,2)
        rows = json.loads((self.root/'result/summary.json').read_text())
        self.assertEqual([r['status'] for r in rows],['done','timeout','done'])
        self.assertEqual(rows[1]['total_tokens'],7)
        self.assertIsNone(rows[1]['score'])
        self.assertTrue((self.root/'result/report.json').is_file())


@unittest.skipUnless(is_built(mfem_dir()), 'MFEM not built')
class RealWorkerTest(unittest.TestCase):
    def test_fixed_DSL_worker_runs_MFEM_without_model_requests(self):
        dsl = HeatDSL.model_validate_json((ROOT/'examples/steady_heat_nafems_t4_2d.json').read_text())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                'ECNU_API_KEY':'local-no-network-test', 'ECNU_BASE_URL':'http://127.0.0.1:9/v1'}):
            result = repeat._one_bounded('unused', Path(tmp), 1., 30., run_timeout=60.,
                accuracy_policy=AccuracyPolicy(mode='report'), initial_dsl=dsl,
                repair_policy='full', max_attempts=0, max_sanity_attempts=0, enable_sanity=False)
            self.assertEqual(result['status'], 'done', (Path(tmp)/'stderr.log').read_text())
            self.assertTrue(result['solver_ok'])
            self.assertEqual(result['total_tokens'], 0)
            self.assertTrue(result['usage_complete'])
            self.assertTrue((Path(tmp)/'case113.gf').is_file())
            self.assertTrue(result['execution']['cleanup_complete'])


if __name__ == '__main__':
    unittest.main()
