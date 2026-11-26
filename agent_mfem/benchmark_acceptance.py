"""One external acceptance protocol for Agent-MFEM and independently written MFEM.

Only adapters know a run's layout. Thresholds, points, references and checks do
not depend on the arm. This module never calls a model, repairs or re-solves.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_mfem.acceptance_artifacts import (
    UnsupportedArtifact, inspect_field, local_file, read_series, sample_vtu,
)
from agent_mfem.evaluation import check_result, equal, overall
from agent_mfem.probe import probe_field, sample_grid

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / 'benchmark/contracts/comparison'


class BenchmarkContract(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    schema_version: int = Field(1, ge=1, le=1)
    case_id: str = Field(pattern=r'^case[1-9][0-9]*$')
    prompt_sha256: str
    expected_model: dict
    reference_files_sha256: dict[str, str]
    final_time_s: float | None = None
    probe_per_axis: int = Field(41, ge=3)
    final_max_relative_error: float = Field(.02, gt=0, lt=1)
    required_output_times_s: list[float]
    max_output_interval_s: float | None = Field(None, gt=0)
    sampled_times_s: list[float]
    series_max_error_K: float | None = Field(None, gt=0)
    threshold_status: str = 'engineering_demo_not_calibrated'
    limitations: list[str]

    @model_validator(mode='after')
    def consistent_scope(self):
        m = self.expected_model
        dim = m.get('dimension')
        if (dim not in (2,3) or len(m.get('origin',[])) != dim or len(m.get('size',[])) != dim
                or any(not math.isfinite(v) for v in m['origin'])
                or any(not math.isfinite(v) or v <= 0 for v in m['size']) or m.get('voids') != []):
            raise ValueError('v1 contracts require a finite 2D/3D rectangular box without voids')
        if self.probe_per_axis % 2 != 1:
            raise ValueError('probe_per_axis must be odd')
        times = self.required_output_times_s
        if any(b <= a for a,b in zip(times,times[1:])):
            raise ValueError('required output times must increase')
        if m.get('problem_type') == 'transient':
            if (self.final_time_s is None or self.final_time_s <= 0 or not times or times[0] != 0
                    or times[-1] != self.final_time_s or m.get('time',{}).get('t_end') != self.final_time_s):
                raise ValueError('transient contract time mismatch')
        elif m.get('problem_type') != 'steady' or self.final_time_s is not None or self.sampled_times_s:
            raise ValueError('invalid steady/transient contract')
        if self.sampled_times_s and (self.series_max_error_K is None or
                any(t not in times or t <= 0 for t in self.sampled_times_s)):
            raise ValueError('sampled times need an error budget and corresponding positive output times')
        return self


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def load_contract(case):
    # Never accept arbitrary paths in place of case IDs.
    if not isinstance(case, str) or not case.startswith('case') or not case[4:].isdigit():
        raise ValueError('invalid case ID')
    path = CONTRACTS / f'{case}.json'
    if not path.is_file():
        return None
    contract = BenchmarkContract.model_validate_json(path.read_text())
    if contract.case_id != case:
        raise ValueError('contract case ID mismatch')
    return contract


def verify_reference(contract):
    for name, expected in contract.reference_files_sha256.items():
        path = ROOT / name
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f'frozen reference changed/missing: {name}')


def model_from_dsl(raw):
    """Adapter to plain physical facts, not a requirement to use HeatDSL/C++ codegen."""
    from agent_mfem.dsl import HeatDSL
    dsl = HeatDSL.from_dict(raw).normalized()
    p, d = dsl['physics'], dsl['domain']
    def compact(value):
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [compact(v) for v in value]
        return value
    model = {'problem_type': dsl['problem']['type'].removesuffix('_heat'),
             'dimension': d['dim'], 'origin': d['origin'], 'size': d['size'],
             'voids': sorted([v['min'] + v['max'] for v in d['voids']]),
             **compact(p)}
    if dsl['numerics']['time']:
        model['time'] = dsl['numerics']['time']
        model['output_interval_s'] = dsl['numerics']['time']['dt'] * dsl['output']['save_every']
    return model


def adapt_run(directory, layout, saved=None):
    """Return the same submission shape without moving or rewriting any artifacts."""
    directory = directory.resolve()
    if layout == 'repeat':
        root = directory
        raw = read_json(root/'healed.json')
        from agent_mfem.dsl import HeatDSL
        dsl = HeatDSL.from_dict(raw)
        name = dsl.output.name
        metadata = {'problem_type': dsl.problem.type.removesuffix('_heat'),
                    'length_unit': 'm', 'temperature_unit': 'degC',
                    'mesh_file': f'{name}.mesh', 'field_file': f'{name}.gf',
                    'pvd_file': f'{name}/{name}.pvd', 'model_spec': model_from_dsl(raw)}
        if dsl.numerics.time:
            from scripts.compare_fields import _read_meta
            sidecar = _read_meta(root/f'{name}.gf') or {}
            if sidecar.get('problem') == 'transient_heat' and 't_end' in sidecar:
                metadata['final_time'] = float(sidecar['t_end'])
        if saved is None and (root.parent/'summary.json').is_file():
            rows = read_json(root.parent/'summary.json')
            index = int(root.name.removeprefix('run'))-1
            saved = rows[index] if 0 <= index < len(rows) else None
        if saved is None:
            execution = None
        else:
            execution = bool(saved.get('status') == 'done' and saved.get('solver_ok') is True
                             and saved.get('solver_phase') == 'done')
    elif layout in ('agent', 'codex'):
        root = directory/'work'
        if layout == 'codex':
            metadata = read_json(root/'output/metadata.json')
        else:
            raw = read_json(root/'final_dsl.json')
            result = read_json(directory/'agent_result.json')
            name = raw['output']['name']
            metadata = {**result, 'problem_type': raw['problem']['type'].removesuffix('_heat'),
                        'length_unit': 'm', 'pvd_file': f'{name}/{name}.pvd',
                        'model_spec': model_from_dsl(raw)}
            if metadata['problem_type'] == 'transient':
                from scripts.compare_fields import _read_meta
                sidecar = _read_meta(root/f'{name}.gf') or {}
                if sidecar.get('problem') == 'transient_heat' and 't_end' in sidecar:
                    metadata['final_time'] = float(sidecar['t_end'])
        process_path = directory/'execution.json'
        fallback = directory/'run.json'
        process = read_json(process_path) if process_path.is_file() else read_json(fallback) if fallback.is_file() else None
        if process is not None and 'returncode' not in process:
            process = None
        execution = None if process is None else (process.get('returncode') == 0 and not process.get('timed_out'))
        if layout == 'agent' and metadata.get('status') != 'done':
            execution = False
    else:
        raise ValueError('layout must be repeat, agent or codex')
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be a JSON object')
    return root, metadata, execution


def equivalent(actual, expected, end):
    if isinstance(expected, dict) and expected.get('type') == 'expression':
        from agent_mfem.dsl import TimeExpression
        target = TimeExpression.model_validate(expected)
        candidate = TimeExpression.model_validate(actual) if isinstance(actual, dict) else None
        return all(equal(candidate.evaluate(t) if candidate else actual, target.evaluate(t))
                   for t in [end*i/64 for i in range(65)])
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and equivalent(actual[k], v, end)
                                                for k, v in expected.items())
    return equal(actual, expected)


def physical_comparison_value(model, key):
    """A 2D XY declaration may include an exactly zero redundant z coordinate.

    Keep the original declaration as evidence. Nonzero z values, booleans,
    extra components and 3D models are never projected away.
    """
    value = model.get(key)
    if (model.get('dimension') == 2 and key in ('origin', 'size')
            and isinstance(value, list) and len(value) == 3
            and type(value[2]) in (int, float) and value[2] == 0):
        return value[:2]
    return value


def sample_points(contract):
    model = contract.expected_model
    if contract.case_id == 'case118':
        from itertools import product
        lengths = model['size']
        # Include all face centres, edge midpoints and corners of the cooling cuboid.
        surface = [p for p in product(*[(0., x/2, x) for x in lengths])
                   if any(v == 0 or v == x for v, x in zip(p, lengths))]
        return sample_grid(lengths, contract.probe_per_axis, origin=model['origin']) + surface
    if contract.case_id == 'case119':
        # Same 774 off-node axial probes for both arms, including boundaries.
        return [(x, y, z) for y, z in ((.001, .002), (.005, .005), (.009, .008))
                for x in (.1*(i+.5)/257 for i in range(257))] + [(0, .005, .005), (.1, .005, .005), (.08, .005, .005)]
    return sample_grid(model['size'], contract.probe_per_axis, origin=model['origin'])


def analytic_values(case, points, time):
    if case == 'case118':
        from scripts.case118_reference import temperatures
        return temperatures(points, t=time).tolist()
    if case == 'case1':
        from scripts.case1_reference import temperatures
        return temperatures(points)
    if case == 'case119':
        from scripts.case119_reference import temperatures
        return temperatures(points, t=time).tolist()
    if case == 'case116':
        from scripts.verify_case116 import temperature
        return [temperature(p[0], time) for p in points]
    raise UnsupportedArtifact('no transient oracle registered')


def difference(actual, expected):
    if len(actual) != len(expected) or not actual or any(
            v is None or not math.isfinite(v) for v in [*actual, *expected]):
        raise ValueError('missing/nonfinite or mismatched field samples')
    delta = [abs(a-b) for a, b in zip(actual, expected)]
    span = max(expected)-min(expected)
    return {'rms_K': math.sqrt(sum(d*d for d in delta)/len(delta)), 'max_K': max(delta),
            'reference_span_K': span, 'relative_max': max(delta)/span if span > 0 else None,
            'samples': len(delta), 'sampling': 'fixed_physical_points_not_mesh_nodes'}


def evaluate_submission(case, root, metadata, execution=None, *, prompt_sha256=None):
    contract = load_contract(case)
    if contract is None:
        return {'schema_version': 1, 'case_id': case, 'overall': 'incomplete', 'checks': [],
                'numerical_status': 'not_run', 'limitations': ['No common contract registered for this case.']}
    root = root.resolve()
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be a JSON object')
    checks = []
    report = {'schema_version': 1, 'protocol': 'mfem-common-acceptance-v1.1', 'case_id': case,
              'contract_sha256': digest(CONTRACTS/f'{case}.json'), 'checks': checks,
              'normalizations': [],
              'threshold_status': contract.threshold_status, 'limitations': contract.limitations,
              'reference_files_sha256': contract.reference_files_sha256, 'artifacts_sha256': {}}
    report['evaluator_files_sha256'] = {p: digest(ROOT/p) for p in (
        'agent_mfem/benchmark_acceptance.py', 'agent_mfem/acceptance_artifacts.py',
        'tools/inspect_field.cpp', 'tools/probe_field.cpp')}
    def record(name, category, fn):
        try:
            passed, actual = fn()
            checks.append(check_result(name, category, 'pass' if passed else 'fail', actual=actual))
            return actual
        except UnsupportedArtifact as exc:
            checks.append(check_result(name, category, 'not_run', message=str(exc)))
        except (OSError, ValueError, KeyError, TypeError, ET.ParseError, subprocess.SubprocessError) as exc:
            checks.append(check_result(name, category, 'fail', message=str(exc)))
        except RuntimeError as exc:
            checks.append(check_result(name, category, 'error', message=str(exc)))
        return None
    checks.append(check_result('execution.completed', 'execution',
                              'not_run' if execution is None else 'pass' if execution else 'fail'))
    if prompt_sha256 is not None:
        checks.append(check_result('input.prompt', 'input', 'pass' if prompt_sha256 == contract.prompt_sha256 else 'fail',
                                   expected=contract.prompt_sha256, actual=prompt_sha256))
    else:
        checks.append(check_result('input.prompt', 'input', 'not_run', message='saved prompt identity unavailable'))
    model = metadata.get('model_spec')
    if model is None:
        checks.append(check_result('physics.declared', 'physics', 'not_run', message='model_spec missing; not inferred from temperatures'))
    elif not isinstance(model, dict):
        checks.append(check_result('physics.declared', 'physics', 'fail', message='model_spec must be an object'))
    else:
        for key, expected in contract.expected_model.items():
            actual = model.get(key)
            comparison = physical_comparison_value(model, key)
            if comparison is not actual:
                report['normalizations'].append({'field': 'physics.'+key,
                    'rule': 'redundant_zero_z_for_2d', 'original': actual, 'comparison': comparison})
            record(f'physics.{key}', 'physics', lambda a=actual, c=comparison, e=expected: (
                equivalent(c, e, contract.final_time_s or 0), a))
    frame_map, native = {}, None
    try:
        verify_reference(contract)
    except (OSError, ValueError, RuntimeError) as exc:
        checks.append(check_result('reference.integrity', 'evaluation', 'error', message=str(exc)))
        return finish(report)
    record('artifacts.units', 'artifacts', lambda: (
        metadata.get('length_unit') == 'm' and metadata.get('temperature_unit') in ('degC', 'K')
        and metadata.get('problem_type') == contract.expected_model['problem_type'],
        {k: metadata.get(k) for k in ('length_unit', 'temperature_unit', 'problem_type')}))
    offset = -273.15 if metadata.get('temperature_unit') == 'K' else 0.
    paths = {}
    def source_artifacts():
        sources = [local_file(root, p.name) for p in sorted(root.glob('*.cpp'))]
        for p in sources:
            report['artifacts_sha256'][p.name] = digest(p)
        return bool(sources), [p.name for p in sources]
    record('artifacts.cpp', 'artifacts', source_artifacts)
    def field_artifacts():
        for key in ('mesh_file', 'field_file'):
            paths[key] = local_file(root, metadata[key])
            report['artifacts_sha256'][metadata[key]] = digest(paths[key])
        return True, inspect_field(paths['mesh_file'], paths['field_file'])
    info = record('artifacts.native_field', 'artifacts', field_artifacts)
    if info is not None:
        m = contract.expected_model
        record('geometry.actual_mesh', 'geometry', lambda: (
            info['dimension'] == m['dimension'] and equal(info['origin'], m['origin'])
            and equal(info['size'], m['size']) and math.isclose(info['volume'], math.prod(m['size']), rel_tol=1e-7), info))
        if contract.final_time_s is not None:
            record('field.timestamp', 'numerical', lambda: (
                equal(metadata.get('final_time'), contract.final_time_s), metadata.get('final_time')))
        def final_field():
            nonlocal native
            if contract.final_time_s is not None and not equal(metadata.get('final_time'), contract.final_time_s):
                raise ValueError('refusing to compare native fields at different/unknown physical times')
            points = sample_points(contract)
            native = probe_field(paths['mesh_file'], paths['field_file'], points, timeout=60)
            native = [None if v is None else v+offset for v in native]
            if case == 'case1':
                expected = analytic_values(case, points, 0)
            else:
                folder = ROOT/'case'/case
                expected = probe_field(folder/'ref.mesh', folder/'ref.gf', points, timeout=60)
            metrics = difference(native, expected)
            if case == 'case1':
                metrics['reference_kind'] = 'closed_form_temperature'
            metrics['limit_relative_max'] = contract.final_max_relative_error
            return metrics['relative_max'] is not None and metrics['relative_max'] <= contract.final_max_relative_error, metrics
        report['field_metrics'] = record('field.final', 'numerical', final_field)
    else:
        checks.append(check_result('field.final', 'numerical', 'not_run', message='native field unavailable'))
    def output_series():
        pvd = local_file(root, metadata['pvd_file'])
        frames = read_series(root, pvd, report['artifacts_sha256'])
        report['artifacts_sha256'][metadata['pvd_file']] = digest(pvd)
        times = [t for t, _ in frames]
        frame_map.update(frames)
        required = contract.required_output_times_s
        ok = all(any(equal(t, s) for s in times) for t in required)
        if contract.max_output_interval_s is not None:
            limit = contract.max_output_interval_s
            ok = ok and all(b-a <= limit or equal(b-a, limit) for a, b in zip(times, times[1:]))
        if contract.final_time_s is not None:
            ok = ok and equal(times[-1], contract.final_time_s) and equal(times[0], 0)
        return ok, {'times_s': times, 'required_times_s': required}
    series = record('output.series', 'output', output_series)
    if contract.sampled_times_s:
        for time in contract.sampled_times_s:
            if series is None:
                checks.append(check_result(f'field.time_{time:g}s', 'numerical', 'not_run',
                                           message='output series could not be read'))
                continue
            def transient_field(t=time):
                parts = next((parts for stamp, parts in frame_map.items() if equal(stamp, t)), None)
                if parts is None:
                    raise ValueError(f'missing required VTK frame at {t:g} s')
                points = sample_points(contract)
                values = sample_vtu(parts, points, contract.expected_model['dimension'], offset)
                metrics = difference(values, analytic_values(case, points, t))
                metrics['limit_K'] = contract.series_max_error_K
                return metrics['max_K'] <= contract.series_max_error_K, metrics
            record(f'field.time_{time:g}s', 'numerical', transient_field)
    if series is not None and native is not None:
        def consistency():
            stamp = contract.final_time_s if contract.final_time_s is not None else max(frame_map)
            parts = next((parts for t, parts in frame_map.items() if equal(t, stamp)), None)
            if parts is None:
                raise ValueError('final VTK frame missing')
            values = sample_vtu(parts, sample_points(contract), contract.expected_model['dimension'], offset)
            metrics = difference(values, native)
            limit = contract.series_max_error_K or contract.final_max_relative_error * (max(native)-min(native))
            metrics['limit_K'] = limit
            return metrics['max_K'] <= limit, metrics
        record('output.final_matches_GF', 'output', consistency)
    record('artifacts.stable', 'artifacts', lambda: (
        all(digest(local_file(root, name)) == expected for name, expected in report['artifacts_sha256'].items()),
        {'files_checked': len(report['artifacts_sha256'])}))
    return finish(report)


def finish(report):
    checks = report['checks']
    report['overall'] = overall(checks)
    for category in ('physics', 'geometry', 'artifacts', 'output', 'numerical'):
        report[category+'_status'] = overall([c for c in checks if c['category'] == category])
    report['quality_status'] = overall([c for c in checks if c['category'] != 'execution'])
    return report


def evaluate_run(case, directory, layout, *, saved=None, prompt_sha256=None):
    if load_contract(case) is None:
        return evaluate_submission(case, directory, {}, prompt_sha256=prompt_sha256)
    try:
        if prompt_sha256 is None:
            prompt = directory/'work/prompt.txt' if layout != 'repeat' else (
                directory.parents[3]/'inputs'/case/'prompt.txt' if len(directory.parents) > 3 else None)
            if prompt is not None and prompt.is_file():
                prompt_sha256 = digest(prompt)
        root, metadata, execution = adapt_run(directory, layout, saved)
        return evaluate_submission(case, root, metadata, execution, prompt_sha256=prompt_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = {'schema_version': 1, 'case_id': case, 'checks': [
            check_result('submission.adapter', 'artifacts', 'fail', message=str(exc))],
            'limitations': ['Submission could not be adapted; other checks were not run.']}
        return finish(report)
