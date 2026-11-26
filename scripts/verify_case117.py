"""Offline partial-face transient benchmark: independent reference, no LLM.

Only the verification copy of rendered C++ receives two read-only audit prints:
the assembled source power and final stored thermal energy. PDE code is intact.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import compile_cpp, compile_and_run
from scripts.case117_reference import temperatures, tensor_temperatures, LENGTHS, POWER
from scripts.verify_case116 import export_check
from scripts.compare_fields import score

CASE = ROOT/'case/case117'
EXAMPLE = ROOT/'examples/transient_heat_partial_face_3d.json'
GLOBAL_POINTS = sample_grid(LENGTHS, 17)
HOT_POINTS = [(x,y,z) for x in (0,.00013,.00037,.0011,.0033,.0077,.01)
              for y in (0,.0007,.0023,.00385,.00415,.0053,.009,.017,.04)
              for z in (0,.0013,.0047,.00585,.00615,.0087,.015,.027,.04)]
POINTS = GLOBAL_POINTS+HOT_POINTS
FIELD_LIMIT_K = 1.
REFERENCE_LIMIT_K = .1


def initial_dsl():
    return HeatDSL.model_validate_json(EXAMPLE.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def samples(folder, stem):
    v = probe_field(folder/f'{stem}.mesh', folder/f'{stem}.gf', POINTS, timeout=120)
    if len(v) != len(POINTS) or any(x is None or not np.isfinite(x) for x in v):
        raise ValueError(f'Missing/nonfinite field samples: {folder}')
    return np.asarray(v)


def error(actual, expected):
    difference = actual-expected
    return {'max_K': float(np.max(np.abs(difference))),
            'rms_K': float(np.sqrt(np.mean(difference**2))),
            'global_max_K': float(np.max(np.abs(difference[:len(GLOBAL_POINTS)]))),
            'near_source_max_K': float(np.max(np.abs(difference[len(GLOBAL_POINTS):]))),
            'max_relative_to_reference_rise': float(np.max(np.abs(difference))/(np.max(expected)-20))}


def audit_code(dsl, estimate_error=True):
    code = render(dsl, dump_solution=True, estimate_error=estimate_error).code
    anchor = '   bload.Assemble();'
    end = '   // ---------- Diagnostics (machine-readable JSON for the agent) ----------'
    if code.count(anchor) != 1 or code.count(end) != 1:
        raise RuntimeError('Renderer changed: cannot place read-only benchmark instrumentation')
    code = code.replace(anchor, anchor+'\n   cout.precision(17);\n   cout << "CASE117_POWER " << bload.Sum() << endl;')
    return code.replace(end, '''   Vector delta_T(T); delta_T -= T0;
   Vector stored_mass(T.Size()); Mform.SpMat().Mult(delta_T, stored_mass);
   cout << "CASE117_ENERGY " << stored_mass.Sum() << endl;
'''+end)


def reference_axes():
    # Refine near the x=0 boundary and both hard source edges; retain the full box.
    return [np.array(v) for v in (
        [0,.00005,.0001,.0002,.0004,.0008,.0012,.002,.003,.004,.006,.008,.01],
        [0,.0005,.001,.0015,.002,.0025,.003,.0035,.00375,.003875,.004,.004125,.00425,.0045,.005,.006,.008,.01,.015,.02,.03,.04],
        [0,.001,.002,.003,.004,.005,.0055,.00575,.005875,.006,.006125,.00625,.0065,.007,.008,.01,.015,.02,.03,.04])]


def midpoints(axis):
    return np.sort(np.concatenate([axis,(axis[:-1]+axis[1:])/2]))


def export_reference(work, exact, refined=False):
    folder = work/('reference_fine' if refined else 'reference')
    folder.mkdir()
    vertices = [midpoints(a) if refined else a for a in reference_axes()]
    mesh = tuple(len(a)-1 for a in vertices)
    axes = [midpoints(a) for a in vertices]
    field = tensor_temperatures(*axes, order=256)
    header = ' '.join(map(str,mesh))+'\n'+'\n'.join(' '.join(map(str,a)) for a in vertices)
    np.savetxt(folder/'nodal_values.txt', field.ravel(), fmt='%.17g',
               header=header, comments='')
    shutil.copy2(CASE/'reference.cpp', folder/'reference.cpp')
    ok, log, binary = compile_cpp(folder/'reference.cpp')
    (folder/'compile.log').write_text(log)
    if not ok:
        raise RuntimeError(log)
    proc = subprocess.run([str(binary), str(folder/'nodal_values.txt')], cwd=folder,
                          capture_output=True, text=True, timeout=120)
    (folder/'stdout.log').write_text(proc.stdout)
    (folder/'stderr.log').write_text(proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return {'mesh':mesh, 'order':2, 'export_error':error(samples(folder,'ref'),exact),
            'ascii_series':export_check(folder,[10])}


def verify(work):
    print('Independent finite-domain heat-kernel quadrature', flush=True)
    exact = {t: temperatures(POINTS,t,order=256) for t in (1.,5.,10.)}
    convergence = {str(t):float(np.max(np.abs(temperatures(POINTS,t,order=512)-exact[t]))) for t in exact}
    image_change = float(np.max(np.abs(temperatures(POINTS,10,images=5)-exact[10.])))
    print(f'Reference quadrature changes: {convergence}', flush=True)
    reference = export_reference(work, exact[10.])
    reference_fine = export_reference(work, exact[10.], refined=True)
    print(f"Reference GF interpolation max={reference['export_error']['max_K']:.6g} K", flush=True)
    rows = {}
    configs = [('baseline',(10,20,20),1,.05,10.), ('space_fine',(20,40,40),1,.05,10.),
               ('p2',(10,20,20),2,.05,10.), ('time_coarse',(10,20,20),2,.5,10.),
               ('time_fine',(10,20,20),2,.025,10.),
               ('early',(10,20,20),2,.025,1.), ('middle',(10,20,20),2,.025,5.)]
    for name, mesh, order, dt, t in configs:
        print(f'{name}: mesh={mesh}, order={order}, dt={dt}, t={t}', flush=True)
        raw = initial_dsl().normalized()
        raw['domain']['mesh']['resolution'] = list(mesh)
        raw['numerics']['time'].update(dt=dt,t_end=t)
        raw['numerics']['fem']['order'] = order
        raw['output']['save_every'] = round(1/dt)
        dsl = HeatDSL.model_validate(raw)
        folder = work/name
        folder.mkdir()
        save(folder/'dsl.json',dsl.normalized())
        cpp = folder/'solve.cpp'
        measure_zz = name in ('baseline','p2')
        cpp.write_text(audit_code(dsl, estimate_error=measure_zz))
        report = compile_and_run(cpp, timeout=240)
        save(folder/'run_report.json',asdict(report))
        if not report.ok:
            raise RuntimeError(f'{name} failed: {folder / "run_report.json"}')
        def measurement(label):
            match = re.search(rf'^CASE117_{label} (\S+)$', report.stdout, re.M)
            if not match or not np.isfinite(float(match[1])):
                raise ValueError(f'Missing audit measurement {label}')
            return float(match[1])
        row = {'mesh':mesh,'order':order,'dt_s':dt,'t_s':t,'diag':report.diag,
               'zz_measured':measure_zz,
               'physical':asdict(phys_check(report.diag,dsl)),
               'assembled_power_W':measurement('POWER'),'stored_energy_J':measurement('ENERGY'),
               'error':error(samples(folder,'case117'),exact[t]),
               'ascii_series':export_check(folder,list(np.arange(0,t+1)))}
        rows[name] = row
        save(work/'attempts.json',rows)
        print(f"  Max={row['error']['max_K']:.6g} K; power={row['assembled_power_W']:.9g} W",flush=True)
    comparison = score(work/'reference/ref.gf',work/'time_fine/case117.gf',probe=17)
    checks = {
        'reference_quadrature':max(convergence.values())<1e-4,
        'reference_image_truncation':image_change<1e-8,
        'reference_GF_interpolation':reference['export_error']['max_K']<REFERENCE_LIMIT_K,
        'reference_refinement':reference_fine['export_error']['max_K']<reference['export_error']['max_K'],
        'reference_ascii':reference['ascii_series'],
        'power_2_4_W':all(abs(r['assembled_power_W']-POWER)<1e-8 for r in rows.values()),
        'positive_bounded_storage':all(0<r['stored_energy_J']<=POWER*r['t_s']*(1+1e-6) for r in rows.values()),
        'physical_and_solver':all(r['physical']['ok'] and r['diag']['converged'] and r['diag']['nonfinite_nodes']==0 for r in rows.values()),
        'complete_steps_and_series':all(r['diag']['steps']==round(r['t_s']/r['dt_s']) and r['ascii_series'] for r in rows.values()),
        'spatial_refinement_reduces_error':rows['space_fine']['error']['max_K']<rows['baseline']['error']['max_K'],
        'p_refinement_reduces_error':rows['p2']['error']['max_K']<rows['baseline']['error']['max_K'],
        'time_refinement_reduces_error':rows['time_fine']['error']['max_K']<rows['time_coarse']['error']['max_K'],
        'three_times_within_budget':all(rows[n]['error']['max_K']<=FIELD_LIMIT_K for n in ('early','middle','time_fine')),
        'final_GF_comparison':comparison.max<FIELD_LIMIT_K and comparison.missed==0,
        'zz_evidence_available':all(r['diag']['zz']['status']=='ok' for r in rows.values() if r['zz_measured']),
    }
    return {'case':'case117','llm_calls':0,'kind':'offline_fixed_DSL_validation',
            'reference_kind':'independent_finite_domain_heat_kernel_with_time_quadrature',
            'sample_count':len(POINTS),'field_limit_K':FIELD_LIMIT_K,'reference_limit_K':REFERENCE_LIMIT_K,
            'quadrature_change_K':convergence,'image_change_K':image_change,
            'reference':reference,'reference_fine':reference_fine,'rounds':rows,'final_comparison':asdict(comparison),
            'checks':checks,'passed':all(checks.values())}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT/'out').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='case117_',dir=ROOT/'out'))
    print(f'Artifacts: {work}',flush=True)
    result = verify(work)
    save(work/'verification.json',result)
    if result['passed']:
        from scripts.prepare_references import install_reference
        base,fine = result['reference'],result['reference_fine']
        install_reference(117,work/'reference_fine',base['export_error']['max_K'],fine['export_error']['max_K'],
                          base['ascii_series'] and fine['ascii_series'])
    for check, passed in result['checks'].items():
        print(f"{'PASS' if passed else 'FAIL'} {check}")
    print(f'Report: {work / "verification.json"}')
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
