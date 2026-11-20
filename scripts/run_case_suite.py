"""Prepare/run serial multi-case Agent experiments. Default is a zero-API dry run."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.summarize_case_suite import write_report
from agent_mfem.process_control import bounded_process
from agent_mfem.accuracy import AccuracyPolicy


ACCURACY_ARMS = {
    'accuracy_report': ('report', 'llm'),
    'accuracy_p_first': ('adaptive', 'p_first'),
    'accuracy_h_first': ('adaptive', 'h_first'),
    'accuracy_llm': ('adaptive', 'llm'),
}


class Case(BaseModel):
    model_config = ConfigDict(extra='forbid')
    case: str = Field(pattern=r'^case[1-9][0-9]*$')
    family: str
    split: Literal['development', 'heldout'] = 'development'
    reference_tolerance: FiniteFloat = Field(.02, gt=0)
    probe: int = Field(17, ge=2)
    initial_dsl: str | None = None


class Suite(BaseModel):
    model_config = ConfigDict(extra='forbid')
    schema_version: Literal[1] = 1
    name: str
    notes: str = ''
    cases: list[Case] = Field(min_length=1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate(suite, args):
    names = [c.case for c in suite.cases]
    if len(set(names)) != len(names):
        raise ValueError('用例ID不能重复')
    groups = {}
    for case in suite.cases:
        if groups.setdefault(case.family, case.split) != case.split:
            raise ValueError(f'{case.family}: 同一基础物理问题不能跨development/heldout')
        folder = ROOT / 'case' / case.case
        for name in ('prompt.txt', 'ref.mesh', 'ref.gf'):
            if not (folder / name).is_file() or not (folder / name).stat().st_size:
                raise ValueError(f'缺少输入 {folder / name}；先准备参考文件')
        from agent_mfem.benchmark_acceptance import load_contract, verify_reference
        contract = load_contract(case.case)
        if contract is not None:
            verify_reference(contract)
            if digest(folder/'prompt.txt') != contract.prompt_sha256:
                raise ValueError(f'{case.case}: NL已变更，需显式更新共同验收契约')
        if args.entry == 'dsl':
            if not case.initial_dsl:
                raise ValueError(f'{case.case}未配置initial_dsl；不能用参考答案或其他用例DSL替代')
            from agent_mfem.dsl import HeatDSL
            HeatDSL.model_validate_json((ROOT / case.initial_dsl).read_text())


def prepare(suite, args):
    validate(suite, args)  # All cases checked before any process/model is started.
    batch = (args.output_dir or ROOT / 'workspace/case_suites' /
             (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])).resolve()
    batch.mkdir(parents=True, exist_ok=False)
    tracked = {}
    for path in sorted((ROOT/'benchmark/contracts/comparison').glob('*.json')):
        tracked[str(path)] = digest(path)
    for path in sorted((ROOT/'tools').glob('*.cpp')):
        tracked[str(path)] = digest(path)
    for path in sorted((ROOT / 'agent_mfem').rglob('*.py')):
        tracked[str(path)] = digest(path)
    for name in ('repeat_case.py', 'repeat_case_worker.py', 'run_case_suite.py', 'summarize_case_suite.py',
                 'compare_fields.py', 'check_case100.py', 'check_case105_107.py', 'verify_case119.py'):
        path = ROOT / 'scripts' / name
        tracked[str(path)] = digest(path)
    jobs = []
    for index, case in enumerate(suite.cases):
        folder = ROOT / 'case' / case.case
        inputs = batch / 'inputs' / case.case
        inputs.mkdir(parents=True)
        (inputs / 'prompt.txt').write_bytes((folder / 'prompt.txt').read_bytes())
        for path in folder.iterdir():
            if path.name in ('prompt.txt', 'ref.gf', 'ref.mesh', 'ref.meta', 'reference.json') or path.suffix == '.geo':
                tracked[str(path.resolve())] = digest(path)
        initial = None
        if args.entry == 'dsl':
            path = ROOT / case.initial_dsl
            tracked[str(path.resolve())] = digest(path)
            initial = inputs / 'initial_dsl.json'
            initial.write_bytes(path.read_bytes())
            tracked[str(initial)] = digest(initial)
        # Alternate the first arm across cases; repetitions are independent child runs.
        arms = args.arms[index % len(args.arms):] + args.arms[:index % len(args.arms)]
        for arm in arms:
            work = batch / 'jobs' / f'{len(jobs)+1:03d}_{case.case}_{arm}'
            work.mkdir(parents=True)
            mode, strategy = ACCURACY_ARMS.get(arm, (args.accuracy_mode, args.accuracy_strategy))
            command = [sys.executable, str(ROOT / 'scripts/repeat_case.py'), str(folder),
                       '-k', str(args.repeats), '--tol', str(case.reference_tolerance),
                       '--probe', str(case.probe), '--temperature', str(args.temperature),
                       '--accuracy-mode', mode, '--timeout', str(args.solve_timeout),
                       '--run-timeout', str(args.run_timeout),
                       '--output-dir', str(work / 'result')]
            for flag, value in (
                ('--accuracy-target', args.accuracy_target),
                ('--max-accuracy-attempts', args.max_accuracy_attempts),
                ('--accuracy-max-order', args.accuracy_max_order),
                ('--accuracy-max-dofs', args.accuracy_max_dofs),
            ):
                command += [flag, str(value)]
            if strategy is not None:
                command += ['--accuracy-strategy', strategy]
            if args.accuracy_lock_order:
                command.append('--accuracy-lock-order')
            if args.accuracy_lock_mesh:
                command.append('--accuracy-lock-mesh')
            if initial:
                command += ['--initial-dsl', str(initial)]
            if args.no_sanity:
                command.append('--no-sanity')
            if arm == 'rules' or arm in ACCURACY_ARMS:
                command += ['--repair-policy', 'deterministic_only']
            elif arm == 'no_repair':
                command += ['--max-attempts', '0', '--max-sanity-attempts', '0']
            elif arm == 'snapshot_off':
                command.append('--no-state-snapshot')
            jobs.append({'case': case.case, 'family': case.family, 'split': case.split, 'arm': arm,
                         'accuracy_mode': mode, 'accuracy_strategy': strategy,
                         'repair_policy': 'deterministic_only' if arm == 'rules' or arm in ACCURACY_ARMS else 'full',
                         'reference_tolerance': case.reference_tolerance, 'status': 'prepared',
                         'command': command, 'output_dir': str(work / 'result'), 'directory': str(work)})
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True)
    protocol = {'schema_version': 1, 'suite': suite.model_dump(), 'entry': args.entry,
                'repeats': args.repeats, 'temperature': args.temperature, 'jobs': jobs,
                'accuracy_mode': args.accuracy_mode, 'job_wall_timeout_s': args.job_timeout,
                'accuracy_policy': args.accuracy_policy.model_dump(),
                'run_wall_timeout_s': args.run_timeout,
                'python': sys.version, 'platform': platform.platform(),
                'git_commit': git.stdout.strip(), 'git_dirty': bool(dirty.stdout.strip()),
                'files_sha256': tracked, 'status': 'prepared',
                'limitations': ['Model alias is recorded by each child; alias does not pin provider weights.',
                    'Sources/assets remain at original paths and are hash-checked before/after jobs; not a filesystem sandbox.',
                    'Ordinary repair and accuracy decision arms are separate; proactive result_review is not enabled.',
                    'Case-specific external checkers differ in scope. GF error and ZZ do not prove NL compliance.']}
    save(batch / 'experiment.json', protocol)
    return batch, protocol


def unchanged(protocol):
    for name, expected in protocol['files_sha256'].items():
        if not Path(name).is_file() or digest(Path(name)) != expected:
            raise ValueError(f'实验输入或源码发生变化，停止后续任务: {name}')


def execute(job, timeout):
    folder = Path(job['directory'])
    try:
        result = bounded_process(job['command'], ROOT, folder / 'stdout.log', folder / 'stderr.log', timeout,
            execution_path=folder / 'execution.json', grace=3.,
            progress=lambda elapsed: print(f"  {job['case']}/{job['arm']}: {elapsed:.0f}s; log={folder/'stdout.log'}", flush=True))
    except (OSError, RuntimeError, KeyboardInterrupt):
        path = folder / 'execution.json'
        if path.is_file():
            job['execution'] = json.loads(path.read_text())
            if job['execution'].get('cleanup_complete') is False:
                job.update(status='error', error='process_cleanup_failed')
        raise
    return {**result, 'wall_seconds': result['elapsed_seconds']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='可选：筛选清单中的case119等ID')
    parser.add_argument('--suite', type=Path, default=ROOT / 'benchmark/suites/smoke.json')
    parser.add_argument('--run', action='store_true', help='实际运行，会调用已配置模型')
    parser.add_argument('--dry-run', action='store_true', help='只准备计划；优先于--run')
    parser.add_argument('--entry', choices=('nl', 'dsl'), default='nl')
    parser.add_argument('--arms', nargs='+', choices=('full', 'rules', 'no_repair', 'snapshot_off', *ACCURACY_ARMS), default=['full'])
    parser.add_argument('-k', '--repeats', type=int, default=5)
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--accuracy-mode', choices=('report', 'adaptive'), default='report')
    parser.add_argument('--accuracy-strategy', choices=('llm', 'p_first', 'h_first'),
                        help='单一精度策略；专用accuracy_*实验组会分别固定模式与策略')
    parser.add_argument('--accuracy-target', type=float, default=.02)
    parser.add_argument('--max-accuracy-attempts', type=int, default=2)
    parser.add_argument('--accuracy-max-order', type=int, default=4)
    parser.add_argument('--accuracy-max-dofs', type=int, default=200000)
    parser.add_argument('--accuracy-lock-order', action='store_true')
    parser.add_argument('--accuracy-lock-mesh', action='store_true')
    parser.add_argument('--no-sanity', action='store_true', help='仅固定DSL隔离实验；对所有组一致关闭')
    parser.add_argument('--solve-timeout', type=float, default=120., help='单次求解进程限时（秒）')
    parser.add_argument('--run-timeout', type=float, default=900., help='每轮独立的完整流程墙钟预算（秒）')
    parser.add_argument('--job-timeout', type=float, default=None,
                        help='可选：每个case/arm全部k轮的额外总限时；默认不共享限时')
    parser.add_argument('--output-dir', type=Path, help='新批次目录；拒绝覆盖已有目录')
    args = parser.parse_args()
    try:
        if args.repeats < 1 or len(set(args.arms)) != len(args.arms):
            raise ValueError('重复次数须为正，实验组不得重复')
        if (not math.isfinite(args.temperature) or
                any(not math.isfinite(v) or v <= 0 for v in (args.solve_timeout, args.run_timeout)) or
                args.job_timeout is not None and (not math.isfinite(args.job_timeout) or args.job_timeout <= 0)):
            raise ValueError('超时须为有限正数，temperature须有限')
        if args.no_sanity and args.entry != 'dsl':
            raise ValueError('--no-sanity只用于固定DSL实验')
        if set(args.arms) & ACCURACY_ARMS.keys():
            if args.entry != 'dsl' or set(args.arms) - ACCURACY_ARMS.keys():
                raise ValueError('精度决策实验只允许固定DSL入口及accuracy_*组；不要混入普通修复消融')
            if args.accuracy_strategy is not None:
                raise ValueError('accuracy_*组已固定各自策略，不接受--accuracy-strategy覆盖')
        if 'snapshot_off' in args.arms and (args.entry != 'nl' or set(args.arms) - {'full', 'snapshot_off'}):
            raise ValueError('快照消融只比较NL入口的full/snapshot_off')
        if len(set(args.arms) & {'full', 'rules', 'no_repair'}) > 1 and args.entry != 'dsl':
            raise ValueError('修复消融请使用--entry dsl，避免把解析差异混入修复效果')
        if 'no_repair' in args.arms and args.accuracy_mode != 'report':
            raise ValueError('no_repair需report模式，避免ZZ分支继续修复')
        args.accuracy_policy = AccuracyPolicy(
            mode=args.accuracy_mode, strategy=args.accuracy_strategy, relative_target=args.accuracy_target,
            max_attempts=args.max_accuracy_attempts, max_order=args.accuracy_max_order,
            max_dofs=args.accuracy_max_dofs, allow_order_increase=not args.accuracy_lock_order,
            allow_mesh_refinement=not args.accuracy_lock_mesh)
        suite = Suite.model_validate_json(args.suite.read_text())
        if args.cases:
            if len(set(args.cases)) != len(args.cases) or set(args.cases) - {c.case for c in suite.cases}:
                raise ValueError('筛选ID重复或不在suite清单中')
            suite.cases = [c for c in suite.cases if c.case in args.cases]
        batch, protocol = prepare(suite, args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'Batch: {batch}', flush=True)
    print(f"Jobs: {len(protocol['jobs'])}; planned runs: {len(protocol['jobs'])*args.repeats}", flush=True)
    if not args.run or args.dry_run:
        write_report(batch, batch / 'report', external=False)
        print('仅准备计划，未调用模型或求解器；检查experiment.json后加--run执行。', flush=True)
        return 0
    protocol['status'] = 'running'
    try:
        for job in protocol['jobs']:
            unchanged(protocol)
            job['status'] = 'running'
            save(batch / 'experiment.json', protocol)
            print(f"START {job['case']}/{job['arm']}; output={job['output_dir']}", flush=True)
            try:
                job.update(execute(job, args.job_timeout))
            except OSError as exc:
                job.update(status='error', error=str(exc))
            if job['status'] == 'completed' and not (Path(job['output_dir']) / 'summary.json').is_file():
                job.update(status='error', error='child exited without summary.json')
            unchanged(protocol)
            save(batch / 'experiment.json', protocol)
            target = batch / 'reports' / f"after_job_{protocol['jobs'].index(job)+1:03d}"
            result = write_report(batch, target)
            print(f"FINISH {job['case']}/{job['arm']}: {job['status']}; counts={result['counts']}", flush=True)
        protocol['status'] = 'completed'
    except KeyboardInterrupt:
        protocol['status'] = 'interrupted'
        for job in protocol['jobs']:
            if job['status'] == 'running':
                job['status'] = 'interrupted'
    except (OSError, ValueError, RuntimeError) as exc:
        protocol.update(status='error', error=str(exc))
    finally:
        save(batch / 'experiment.json', protocol)
        result = write_report(batch, batch / 'report')
        print(f"Final report: {batch / 'report/SUMMARY.md'}", flush=True)
    if protocol['status'] == 'interrupted':
        return 130
    return 0 if protocol['status'] == 'completed' and all(j['status'] == 'completed' for j in protocol['jobs']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
