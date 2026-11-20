"""Batch protocols, partial failure accounting, zero-API preparation and fixed DSLs."""
import argparse
import asyncio
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from scripts import run_case_suite as batch
from scripts import summarize_case_suite as reporting
from scripts import repeat_case as repeat
from agent_mfem.dsl import HeatDSL
from agent_mfem.runner import is_built, mfem_dir

ROOT = Path(__file__).resolve().parents[1]


class CaseSuiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'scripts').mkdir()
        (self.root / 'agent_mfem').mkdir()
        for name in ('repeat_case.py', 'repeat_case_worker.py', 'run_case_suite.py', 'summarize_case_suite.py', 'compare_fields.py',
                     'check_case100.py', 'check_case105_107.py', 'verify_case119.py'):
            (self.root / 'scripts' / name).write_text('# test fixture\n')
        for number in (1, 2):
            folder = self.root / f'case/case{number}'
            folder.mkdir(parents=True)
            for name in ('ref.gf', 'ref.mesh', 'prompt.txt'):
                if number == 1 and name == 'prompt.txt':
                    (folder / name).write_bytes((ROOT/'case/case1/prompt.txt').read_bytes())
                else:
                    (folder / name).write_text('test input\n')
        (self.root / 'initial.json').write_bytes((ROOT / 'examples/transient_heat_time_boundary_3d.json').read_bytes())
        self.suite = self.root / 'suite.json'
        self.suite.write_text(json.dumps({'name': 'test', 'cases': [
            {'case': f'case{n}', 'family': f'family{n}', 'initial_dsl': 'initial.json'} for n in (1, 2)]}))

    def main(self, args, execute=None):
        with patch.object(batch, 'ROOT', self.root), \
             patch.object(sys, 'argv', ['run_case_suite.py', '--suite', str(self.suite), *args]), \
             patch.object(batch, 'execute', side_effect=execute) as worker, redirect_stdout(io.StringIO()):
            code = batch.main()
        directory = next((self.root / 'workspace/case_suites').iterdir())
        return code, directory, worker

    def test_dry_run_overrides_run_and_keeps_oracles_out_of_prompt(self):
        code, directory, worker = self.main(['--run', '--dry-run', '-k', '2'])
        self.assertEqual(code, 0)
        worker.assert_not_called()
        plan = reporting.read_json(directory / 'experiment.json')
        self.assertEqual(len(plan['jobs']), 2)
        self.assertEqual((directory / 'inputs/case1/prompt.txt').read_bytes(),
                         (self.root / 'case/case1/prompt.txt').read_bytes())
        self.assertFalse(list((directory / 'inputs').rglob('ref.gf')))
        summary = reporting.read_json(directory / 'report/summary.json')
        self.assertEqual(summary['counts']['planned_runs'], 4)
        self.assertEqual(summary['counts']['not_run'], 4)
        self.assertEqual(summary['counts']['reference_pass'], 0)

    def test_fixed_DSL_arms_share_input_and_disable_both_repair_budgets(self):
        _, directory, _ = self.main(['case1', '--entry', 'dsl', '--arms', 'no_repair', 'rules', 'full'])
        jobs = reporting.read_json(directory / 'experiment.json')['jobs']
        self.assertEqual(len(jobs), 3)
        paths = [j['command'][j['command'].index('--initial-dsl') + 1] for j in jobs]
        self.assertEqual(len(set(paths)), 1)
        command = jobs[0]['command']
        for flag in ('--max-attempts', '--max-sanity-attempts'):
            self.assertEqual(command[command.index(flag) + 1], '0')
        self.assertIn('deterministic_only', jobs[1]['command'])

    def test_round_deadline_is_forwarded_and_job_budget_is_optional(self):
        _, directory, _ = self.main(['--run-timeout', '42', '-k', '3'])
        plan = reporting.read_json(directory / 'experiment.json')
        self.assertEqual(plan['run_wall_timeout_s'], 42)
        self.assertIsNone(plan['job_wall_timeout_s'])
        for job in plan['jobs']:
            command = job['command']
            self.assertEqual(command[command.index('--run-timeout') + 1], '42.0')
        self.assertEqual(plan['repeats'], 3)

    def test_accuracy_arms_share_DSL_and_budgets_but_select_distinct_policies(self):
        _, directory, _ = self.main(['case1', '--entry', 'dsl', '--no-sanity',
            '--arms', *batch.ACCURACY_ARMS, '--accuracy-target', '.03',
            '--max-accuracy-attempts', '3', '--accuracy-max-order', '5', '--accuracy-max-dofs', '9000'])
        plan = reporting.read_json(directory / 'experiment.json')
        jobs = plan['jobs']
        self.assertEqual(len(jobs), 4)
        paths = {j['command'][j['command'].index('--initial-dsl') + 1] for j in jobs}
        self.assertEqual(len(paths), 1)
        for job in jobs:
            command = job['command']
            mode, strategy = batch.ACCURACY_ARMS[job['arm']]
            self.assertEqual(command[command.index('--accuracy-mode') + 1], mode)
            self.assertEqual(command[command.index('--accuracy-strategy') + 1], strategy)
            self.assertEqual(command[command.index('--repair-policy') + 1], 'deterministic_only')
            self.assertEqual(command[command.index('--max-accuracy-attempts') + 1], '3')
            self.assertEqual(command[command.index('--accuracy-max-order') + 1], '5')
            self.assertEqual(command[command.index('--accuracy-max-dofs') + 1], '9000')
            self.assertIn('--no-sanity', command)
            self.assertEqual(job['accuracy_mode'], mode)
            self.assertEqual(job['accuracy_strategy'], strategy)
        self.assertEqual(plan['accuracy_policy']['relative_target'], .03)

    def test_preflight_rejects_all_missing_inputs_before_starting(self):
        (self.root / 'case/case2/ref.mesh').unlink()
        with patch.object(batch, 'ROOT', self.root), patch.object(batch, 'execute') as worker, \
             patch.object(sys, 'argv', ['run_case_suite.py', '--suite', str(self.suite), '--run']), \
             redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            batch.main()
        worker.assert_not_called()
        self.assertFalse((self.root / 'workspace').exists())

    def test_rejects_variant_leakage_and_confounding_arms(self):
        suite = batch.Suite.model_validate({'name': 'bad', 'cases': [
            {'case': 'case1', 'family': 'same'}, {'case': 'case2', 'family': 'same', 'split': 'heldout'}]})
        with patch.object(batch, 'ROOT', self.root), self.assertRaisesRegex(ValueError, '不能跨'):
            batch.validate(suite, argparse.Namespace(entry='nl'))
        for args in (['--arms', 'no_repair', 'full'], ['--entry', 'dsl', '--arms', 'snapshot_off'],
                     ['--arms', 'no_repair', '--accuracy-mode', 'adaptive'],
                     ['--arms', 'accuracy_llm'],
                     ['--entry', 'dsl', '--arms', 'accuracy_llm', 'rules'],
                     ['--entry', 'dsl', '--arms', 'accuracy_llm', '--accuracy-strategy', 'p_first'],
                     ['--accuracy-max-dofs', '0']):
            with self.subTest(args=args), patch.object(batch, 'ROOT', self.root), \
                 patch.object(sys, 'argv', ['run_case_suite.py', '--suite', str(self.suite), *args]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                batch.main()

    def test_failure_continues_and_incomplete_tokens_stay_unknown(self):
        def worker(job, timeout):
            folder = Path(job['output_dir'])
            folder.mkdir()
            (folder / 'run01').mkdir()
            if job['case'] == 'case1':
                return {'status': 'timeout', 'returncode': -15}
            row = {'status': 'done', 'reference_status': 'PASS', 'score': {'rms': .1, 'max': .2, 'span': 10, 'rel_max': .02},
                   'accuracy': {'status': 'needs_refinement'}, 'total_tokens': None, 'usage_complete': False}
            (folder / 'summary.json').write_text(json.dumps([row]))
            return {'status': 'completed', 'returncode': 0}
        code, directory, worker = self.main(['--run', '-k', '2'], worker)
        self.assertEqual(code, 1)
        self.assertEqual(worker.call_count, 2)
        result = reporting.read_json(directory / 'report/summary.json')
        self.assertEqual(len(result['rows']), 4)
        self.assertEqual(result['rows'][0]['flow'], 'timeout')
        self.assertEqual(result['rows'][1]['flow'], 'not_run')
        self.assertIsNone(result['rows'][2]['total_tokens'])
        self.assertEqual(result['counts']['reference_pass'], 1)
        self.assertEqual(result['counts']['zz_satisfied'], 0)
        self.assertEqual(result['counts']['external_pass'], 0)

    def test_input_changes_stop_later_jobs(self):
        def worker(job, timeout):
            (self.root / 'case/case1/prompt.txt').write_text('changed')
            return {'status': 'completed', 'returncode': 0}
        code, directory, worker = self.main(['--run'], worker)
        self.assertEqual(code, 1)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(reporting.read_json(directory / 'experiment.json')['status'], 'error')

    def test_common_acceptance_keeps_parse_failure_without_DSL_as_failure(self):
        output=self.root/'result'
        (output/'run01').mkdir(parents=True)
        (output/'summary.json').write_text(json.dumps([{'status':'parse_failed','dsl':None}]))
        (self.root/'experiment.json').write_text(json.dumps({'entry':'nl','repeats':1,'jobs':[
            {'case':'case113','family':'nafems_t4','split':'development','arm':'full',
             'status':'completed','reference_tolerance':.02,'output_dir':str(output)}]}))
        result=reporting.collect(self.root)[0]
        self.assertEqual(result['flow'],'parse_failed')
        self.assertEqual(result['acceptance_status'],'FAIL')
        self.assertEqual(result['external_status'],'FAIL')

    def test_interruption_keeps_completed_rows_and_report_only_does_not_overwrite(self):
        def worker(job, timeout):
            folder = Path(job['output_dir'])
            folder.mkdir()
            (folder / 'run01').mkdir()
            (folder / 'run02').mkdir()
            (folder / 'summary.json').write_text(json.dumps([{'status': 'done', 'reference_status': 'PASS'}]))
            raise KeyboardInterrupt()
        code, directory, _ = self.main(['--run', '-k', '2'], worker)
        self.assertEqual(code, 130)
        first = reporting.read_json(directory / 'report/summary.json')
        self.assertEqual(first['rows'][0]['flow'], 'done')
        self.assertEqual(first['rows'][1]['flow'], 'interrupted')
        before = {p: p.read_bytes() for p in directory.rglob('*') if p.is_file()}
        with patch.object(sys, 'argv', ['summarize_case_suite.py', str(directory), '--no-external-checks']), \
             patch.object(reporting, 'external_check') as check, redirect_stdout(io.StringIO()):
            self.assertEqual(reporting.main(), 0)
        check.assert_not_called()
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)

    def test_real_subprocess_timeout_and_log(self):
        folder = self.root / 'process'
        folder.mkdir()
        job = {'case': 'test', 'arm': 'test', 'directory': str(folder),
               'command': [sys.executable, '-c', 'import time; print("started", flush=True); time.sleep(10)']}
        with patch.object(batch, 'ROOT', self.root), redirect_stdout(io.StringIO()):
            result = batch.execute(job, .3)
        self.assertEqual(result['status'], 'timeout')
        self.assertIsNotNone(result['returncode'])
        self.assertIn('started', (folder / 'stdout.log').read_text())

    def test_repeat_CLI_forwards_experiment_flags_and_refuses_overwrite(self):
        from scripts.compare_fields import Score
        row = {'status': 'done', 'halt_reason': None, 'attempts': 0, 'parse_rounds': None,
               'asked': [], 'tool_calls': None, 'assumptions': [], 'dsl': None, 'seconds': 0.,
               'accuracy_mode': 'report', 'accuracy': None}
        output = self.root / 'experiment'
        args = ['repeat_case.py', str(self.root / 'case/case1'), '-k', '1', '--output-dir', str(output),
                '--initial-dsl', str(self.root / 'initial.json'), '--repair-policy', 'deterministic_only',
                '--max-attempts', '0', '--max-sanity-attempts', '0', '--no-sanity', '--no-state-snapshot',
                '--accuracy-mode', 'adaptive', '--accuracy-strategy', 'h_first',
                '--max-accuracy-attempts', '3', '--accuracy-max-dofs', '9999', '--accuracy-lock-order']
        with patch.object(repeat, 'ROOT', self.root), patch.object(sys, 'argv', args), \
             patch.object(repeat, '_load_env'), patch.object(repeat, 'is_built', return_value=True), \
             patch.object(repeat, '_one_bounded', return_value=row) as one, \
             patch.object(repeat, 'score', return_value=Score(.1, .2, (0,), 10, 1, 1, 0, [0], [1])), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(asyncio.run(repeat.main()), 0)
            options = one.call_args.kwargs
            self.assertIsInstance(options['initial_dsl'], HeatDSL)
            self.assertEqual(options['repair_policy'], 'deterministic_only')
            self.assertEqual(options['max_attempts'], 0)
            self.assertEqual(options['max_sanity_attempts'], 0)
            self.assertFalse(options['enable_sanity'])
            self.assertFalse(options['include_state_snapshot'])
            self.assertEqual(options['accuracy_policy'].strategy, 'h_first')
            self.assertEqual(options['accuracy_policy'].max_attempts, 3)
            self.assertEqual(options['accuracy_policy'].max_dofs, 9999)
            self.assertFalse(options['accuracy_policy'].allow_order_increase)
            metadata = reporting.read_json(output / 'experiment.json')
            self.assertEqual(metadata['entry'], 'fixed_dsl')
            self.assertEqual(metadata['accuracy_policy']['strategy'], 'h_first')
            before = (output / 'summary.json').read_bytes()
            with self.assertRaises(FileExistsError):
                asyncio.run(repeat.main())
            self.assertEqual(one.call_count, 1)
            self.assertEqual((output / 'summary.json').read_bytes(), before)


@unittest.skipUnless(is_built(mfem_dir()), 'MFEM not built')
class FixedDSLRuntimeTest(unittest.TestCase):
    def test_real_solver_entry_skips_NL_and_makes_no_API_calls(self):
        dsl = HeatDSL.model_validate_json((ROOT / 'examples/transient_heat_time_boundary_3d.json').read_text())
        class NoCalls:
            def __init__(self, **kwargs): pass
            async def invoke(self, value): raise AssertionError('No API calls allowed')
        with tempfile.TemporaryDirectory() as tmp, patch.object(repeat, 'LLMClient', NoCalls), \
             patch.object(repeat, 'run_from_intent') as parser:
            result = asyncio.run(repeat._one('unused NL', Path(tmp), 1., 60., initial_dsl=dsl,
                repair_policy='deterministic_only', accuracy_policy=repeat.AccuracyPolicy(mode='report')))
            parser.assert_not_called()
            self.assertEqual(result['status'], 'done')
            self.assertTrue(result['solver_ok'])
            self.assertEqual(result['total_tokens'], 0)
            self.assertTrue(result['usage_complete'])
            self.assertIsNone(result['parse_rounds'])
            self.assertTrue((Path(tmp) / 'healed.json').is_file())
            self.assertTrue((Path(tmp) / 'time_boundary.gf').is_file())


if __name__ == '__main__':
    unittest.main()
