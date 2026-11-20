"""Read saved case-suite results and write a new report; never call an LLM or solve."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text())


def external_check(case, raw, folder):
    """Existing external checkers remain outside model requests and repair loops."""
    from agent_mfem.benchmark_acceptance import digest, evaluate_run, load_contract
    if load_contract(case) is not None:
        # New batches preserve the exact public NL under inputs/. Do not assume
        # current source text is identical to an old run's input.
        batch = folder.parents[3]
        prompt = batch/'inputs'/case/'prompt.txt'
        result = evaluate_run(case, folder, 'repeat',
                              prompt_sha256=digest(prompt) if prompt.is_file() else None)
        return {'status': result['overall'].upper(),
                'scope': 'mfem-common-acceptance-v1', 'details': result}
    if case in ('case105', 'case106', 'case107'):
        from scripts.check_case105_107 import check_requirements
        checks = check_requirements(int(case[4:]), raw)
        return {'status': 'PASS' if all(c['passed'] for c in checks) else 'FAIL',
                'scope': 'declared_DSL_semantics_only', 'details': checks}
    if case == 'case100':
        from scripts.check_case100 import grade
        result = grade(raw)
        return {'status': 'PASS' if result['passed'] else 'FAIL',
                'scope': 'declared_DSL_requirements_only', 'details': result}
    return {'status': 'NOT_RUN', 'scope': 'no_case_specific_checker_registered'}


def collect(batch, *, external=True):
    protocol = read_json(batch / 'experiment.json')
    rows = []
    for job in protocol['jobs']:
        job_execution = job.get('execution') or {}
        execution_file = Path(job.get('directory', '')) / 'execution.json'
        if job.get('directory') and execution_file.is_file():
            try:
                job_execution = read_json(execution_file)
            except (OSError, ValueError):
                job_execution = {'cleanup_complete': False}
        unsafe_job = (job.get('cleanup_complete') is False
                      or job_execution.get('cleanup_complete') is False)
        folder = Path(job['output_dir'])
        summary = folder / 'summary.json'
        try:
            saved = read_json(summary) if summary.exists() else []
            if not isinstance(saved, list) or len(saved) > protocol['repeats']:
                raise ValueError('invalid repeat summary shape/count')
            error = None
        except (OSError, ValueError) as exc:
            saved, error = [], str(exc)
        for index in range(1, protocol['repeats'] + 1):
            run = saved[index - 1] if index <= len(saved) else None
            run_folder = folder / f'run{index:02d}'
            row = {'case': job['case'], 'family': job['family'], 'split': job['split'],
                   'arm': job['arm'], 'entry': protocol['entry'], 'repeat': index,
                   'accuracy_mode': job.get('accuracy_mode', protocol.get('accuracy_mode')),
                   'accuracy_strategy': job.get('accuracy_strategy'),
                   'job_status': job['status'], 'directory': str(run_folder),
                   'reference_tolerance': job['reference_tolerance'], 'collection_error': error}
            if not isinstance(run, dict):
                state = 'error' if error else job['status'] if run_folder.exists() else 'not_run'
                row.update(flow=state, reference_status='NOT_RUN', zz_status='NOT_RUN',
                           external_status='NOT_RUN', total_tokens=None, usage_complete=False,
                           acceptance_status='NOT_RUN', acceptance_numerical='NOT_RUN', acceptance_quality='NOT_RUN',
                           seconds=None, halt_reason=error or job.get('error'))
                rows.append(row)
                continue
            score = run.get('score') or {}
            accuracy = run.get('accuracy') or {}
            row.update(flow=run.get('status'), halt_reason=run.get('halt_reason'),
                       accuracy_mode=run.get('accuracy_mode', row['accuracy_mode']),
                       accuracy_strategy=run.get('accuracy_strategy', row['accuracy_strategy']),
                       numerical_run_seconds=run.get('numerical_run_seconds'),
                       numerical_run_count=run.get('numerical_run_count'),
                       final_ndofs=(run.get('solver_diag') or {}).get('ndofs'),
                       accuracy_actions=run.get('accuracy_actions'),
                       reference_status=run.get('reference_status', 'N/A'),
                       rms_K=score.get('rms'), max_K=score.get('max'), relative_max=score.get('rel_max'),
                       reference_span_K=score.get('span'), zz_status=accuracy.get('status', 'NOT_RUN'),
                       zz_relative=accuracy.get('relative_indicator'),
                       total_tokens=run.get('total_tokens'), usage_complete=run.get('usage_complete', False),
                       seconds=run.get('seconds'), repair_attempts=run.get('attempts'),
                       accuracy_attempts=run.get('accuracy_attempts'), parse_rounds=run.get('parse_rounds'),
                       timed_out=run.get('timed_out', run.get('status') == 'timeout'),
                       run_wall_timeout_s=run.get('run_wall_timeout_s'),
                       clarification_count=len(run.get('asked') or []))
            check = {'status': 'NOT_RUN', 'scope': 'disabled_or_no_valid_solve'}
            from agent_mfem.benchmark_acceptance import load_contract
            common = load_contract(job['case']) is not None
            if unsafe_job or (run.get('execution') or {}).get('cleanup_complete') is False:
                check = {'status': 'ERROR', 'scope': 'unsafe_process_cleanup',
                         'error': 'candidate process cleanup failed; artifacts not evaluated'}
            elif external and (common or (run.get('dsl') and run.get('solver_ok') is True
                    and run.get('phys_check_ok') is True and run.get('solver_phase') == 'done')):
                try:
                    check = external_check(job['case'], run.get('dsl'), run_folder)
                except (OSError, ValueError, RuntimeError, SystemExit, subprocess.SubprocessError) as exc:
                    check = {'status': 'ERROR', 'error': str(exc)}
            row.update(external_status=check['status'], external_check=check)
            details = check.get('details', {}) if check.get('scope') == 'mfem-common-acceptance-v1' else {}
            row.update(acceptance_status=details.get('overall', 'not_run').upper(),
                       acceptance_numerical=details.get('numerical_status', 'not_run').upper(),
                       acceptance_quality=details.get('quality_status', 'not_run').upper())
            rows.append(row)
    return rows


def write_report(batch, target, *, external=True):
    protocol = read_json(batch / 'experiment.json')
    rows = collect(batch, external=external)
    target.mkdir(parents=True, exist_ok=False)
    counts = {'planned_runs': len(rows), 'not_run': sum(r['flow'] == 'not_run' for r in rows),
              'flow_done': sum(r['flow'] == 'done' for r in rows),
              'runs_timeout': sum(r['flow'] == 'timeout' for r in rows),
              'reference_pass': sum(r['reference_status'] == 'PASS' for r in rows),
              'zz_satisfied': sum(r['zz_status'] == 'satisfied' for r in rows),
              'external_pass': sum(r['external_status'] == 'PASS' for r in rows),
              'external_not_run': sum(r['external_status'] == 'NOT_RUN' for r in rows)}
    counts['common_acceptance_pass'] = sum(r.get('acceptance_status') == 'PASS' for r in rows)
    counts.update(jobs_error=sum(j['status'] == 'error' for j in protocol['jobs']),
                  jobs_timeout=sum(j['status'] == 'timeout' for j in protocol['jobs']),
                  jobs_interrupted=sum(j['status'] == 'interrupted' for j in protocol['jobs']))
    payload = {'batch_status': protocol.get('status', 'historical_import'),
               'batch_error': protocol.get('error'), 'counts': counts, 'rows': rows,
               'scope': 'common v1 acceptance for case1/113/116/119; other external scopes differ; NOT_RUN is not PASS'}
    (target / 'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    columns = ['case', 'family', 'split', 'arm', 'entry', 'repeat', 'job_status', 'flow',
               'accuracy_mode', 'accuracy_strategy', 'numerical_run_seconds', 'numerical_run_count', 'final_ndofs',
               'reference_status', 'rms_K', 'max_K', 'relative_max', 'reference_span_K',
               'external_status', 'acceptance_status', 'acceptance_numerical', 'acceptance_quality',
               'zz_status', 'zz_relative', 'total_tokens', 'usage_complete',
               'seconds', 'timed_out', 'run_wall_timeout_s', 'repair_attempts', 'accuracy_attempts', 'parse_rounds', 'clarification_count', 'halt_reason', 'directory']
    with (target / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Case suite results', '', f"Batch: {payload['batch_status']}; error: {payload['batch_error']}", '',
             json.dumps(counts, ensure_ascii=False), '',
             'Flow, reference, external checks and ZZ are separate. Missing checks are not passes.', '',
             '| Case | Arm | Run | Flow | Reference (legacy) | External | Common acceptance | ZZ | Tokens | Seconds |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        def display(key):
            value = r.get(key)
            return 'N/A' if value is None else str(value).replace('|', '\\|').replace('\n', ' ')
        lines.append('| ' + ' | '.join(display(k) for k in
                     ('case', 'arm', 'repeat', 'flow', 'reference_status', 'external_status', 'acceptance_status',
                      'zz_status', 'total_tokens', 'seconds')) + ' |')
    (target / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--no-external-checks', action='store_true', help='只汇总保存的指标，不运行外部场采样')
    args = parser.parse_args()
    target = args.batch / 'reports' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    result = write_report(args.batch.resolve(), target.resolve(), external=not args.no_external_checks)
    print(json.dumps(result['counts'], ensure_ascii=False))
    print(f'Report: {target.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
