"""Offline Robin cuboid benchmark; independent series, MFEM, zero LLM calls."""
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
    sys.path.insert(0,str(ROOT))
from agent_mfem.accuracy import AccuracyPolicy, assess
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import compile_cpp, compile_and_run
from scripts.case118_reference import LENGTHS, RHO_CP, temperatures, stored_energy, outward_power
from scripts.compare_fields import score
from scripts.verify_case116 import export_check

CASE = ROOT/'case/case118'
EXAMPLE = ROOT/'examples/transient_heat_cuboid_convection_3d.json'
TIMES = (1.,10.,30.,60.,120.)
POINTS = sample_grid(LENGTHS,17)+[(x,y,z) for x in (0,.0003,.015,.03,.045,.0597,.06)
                                for y in (0,.0003,.01,.02,.03,.0397,.04)
                                for z in (0,.0003,.005,.01,.015,.0197,.02)]
FIELD_LIMIT_K = .5
REFERENCE_LIMIT_K = .001
INITIAL_ENERGY_J = RHO_CP*np.prod(LENGTHS)*80


def initial_dsl():
    return HeatDSL.model_validate_json(EXAMPLE.read_text())


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def sample(folder,stem):
    values = probe_field(folder/f'{stem}.mesh',folder/f'{stem}.gf',POINTS,timeout=120)
    if len(values)!=len(POINTS) or any(v is None or not np.isfinite(v) for v in values):
        raise ValueError(f'Missing/nonfinite temperatures: {folder}')
    return np.asarray(values)


def error(actual,reference):
    delta = actual-reference
    return {'max_K':float(np.max(np.abs(delta))), 'rms_K':float(np.sqrt(np.mean(delta**2))),
            'max_relative_to_initial_80K':float(np.max(np.abs(delta)))/80}


def audit_code(dsl,estimate_error=False):
    """Read-only audit of every solved step; no change to PDE or solver settings."""
    code = render(dsl,dump_solution=True,estimate_error=estimate_error).code
    anchors = ('   Vector r(w.Size()), Mw(w.Size());','      solver.Mult(r, w);',
               '   // ---------- Diagnostics (machine-readable JSON for the agent) ----------')
    if any(code.count(a)!=1 for a in anchors):
        raise RuntimeError('Renderer changed: cannot place benchmark instrumentation')
    code = code.replace('#include <iostream>','#include <iostream>\n#include <cmath>')
    code = code.replace(anchors[0],anchors[0]+'''
   cout.precision(17);
   double audit_loss=0., audit_max_step=0.;
   Vector audit_delta(w), audit_sink(w.Size()), audit_energy(w.Size());
   audit_delta-=20.; Mform.SpMat().Mult(audit_delta,audit_energy);
   const double audit_initial=audit_energy.Sum();
   double audit_previous=audit_initial;''')
    code = code.replace(anchors[1],anchors[1]+'''
      audit_delta=w; audit_delta-=20.;
      Kform.SpMat().Mult(audit_delta,audit_sink);
      audit_loss+=dt*audit_sink.Sum();
      Mform.SpMat().Mult(audit_delta,audit_energy);
      const double audit_current=audit_energy.Sum();
      const double audit_residual=std::abs(audit_current-audit_previous+dt*audit_sink.Sum())/audit_initial;
      if (audit_residual>audit_max_step) { audit_max_step=audit_residual; }
      audit_previous=audit_current;''')
    return code.replace(anchors[2],'''
   cout << "CASE118_ENERGY " << audit_energy.Sum() << endl;
   cout << "CASE118_LOSS " << audit_loss << endl;
   cout << "CASE118_POWER " << audit_sink.Sum() << endl;
   cout << "CASE118_STEP_BALANCE " << audit_max_step << endl;
'''+anchors[2])


def export_reference(work,exact):
    source = work/'reference_export.cpp'
    shutil.copy2(CASE/'reference.cpp',source)
    ok,log,binary = compile_cpp(source)
    (work/'reference_compile.log').write_text(log)
    if not ok:
        raise RuntimeError(log)
    info = {}
    for name,scale in (('reference',1),('reference_fine',2)):
        folder = work/name
        folder.mkdir()
        proc = subprocess.run([str(binary),str(scale)],cwd=folder,capture_output=True,text=True,timeout=120)
        (folder/'stdout.log').write_text(proc.stdout)
        (folder/'stderr.log').write_text(proc.stderr)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        info[name] = {'scale':scale,'error':error(sample(folder,'ref'),exact),
                      'ascii_series':export_check(folder,TIMES if scale==1 else [120])}
        print(f"{name}: Max interpolation {info[name]['error']['max_K']:.6g} K",flush=True)
    return info


def verify(work):
    exact = {t:temperatures(POINTS,t) for t in TIMES}
    tail = {str(t):float(np.max(np.abs(exact[t]-temperatures(POINTS,t,terms=32)))) for t in TIMES}
    refs = export_reference(work,exact[120.])
    rows = {}
    configs = [('baseline',(12,8,4),1,1.,120.),('space_fine',(24,16,8),1,1.,120.),
               ('p2',(12,8,4),2,1.,120.),('time_coarse',(12,8,4),2,5.,120.),
               ('time_fine',(12,8,4),2,.1,120.)]
    configs += [(f't{t:g}',(12,8,4),2,.1,t) for t in TIMES[:-1]]
    for name,mesh,order,dt,t in configs:
        print(f'{name}: mesh={mesh}, p={order}, dt={dt}, t={t}',flush=True)
        raw = initial_dsl().normalized()
        raw['domain']['mesh']['resolution'] = list(mesh)
        raw['numerics']['fem']['order'] = order
        raw['numerics']['time'].update(t_end=t,dt=dt)
        raw['output']['save_every'] = max(1,round(1/dt))
        dsl = HeatDSL.model_validate(raw)
        folder = work/name
        folder.mkdir()
        cpp = folder/'solve.cpp'
        zz = name in ('baseline','p2')
        cpp.write_text(audit_code(dsl,estimate_error=zz))
        report = compile_and_run(cpp,timeout=240)
        save(folder/'dsl.json',dsl.normalized())
        save(folder/'run_report.json',asdict(report))
        if not report.ok:
            raise RuntimeError(f'{name} failed: see {folder / "run_report.json"}')
        measurements = {}
        for label in ('ENERGY','LOSS','POWER','STEP_BALANCE'):
            match = re.search(rf'^CASE118_{label} (\S+)$',report.stdout,re.M)
            if not match or not np.isfinite(float(match[1])):
                raise ValueError(f'Missing measurement {label}')
            measurements[label] = float(match[1])
        values = sample(folder,'case118')
        row = {'mesh':mesh,'order':order,'dt_s':dt,'t_s':t,'diag':report.diag,
               'physical':asdict(phys_check(report.diag,dsl)), 'error':error(values,exact[t]),
               'stored_energy_J':measurements['ENERGY'],'convective_loss_J':measurements['LOSS'],
               'final_outward_power_W':measurements['POWER'],
               'max_step_energy_closure_relative':measurements['STEP_BALANCE'],
               'discrete_energy_closure_relative':abs(measurements['ENERGY']+measurements['LOSS']-INITIAL_ENERGY_J)/INITIAL_ENERGY_J,
               'stored_energy_relative_error':abs(measurements['ENERGY']-stored_energy(t))/stored_energy(t),
               'power_relative_error':abs(measurements['POWER']-outward_power(t))/outward_power(t),
               'symmetry_max_K':float(np.max(np.abs(values[-343:].reshape(7,7,7)-values[-343:].reshape(7,7,7)[::-1,::-1,::-1]))),
               'ascii_series':export_check(folder, TIMES if name=='time_fine' else [t]),
               'zz':assess(dsl,report.diag,AccuracyPolicy()).as_dict() if zz else None}
        rows[name] = row
        save(work/'attempts.json',rows)
        print(f"  Max={row['error']['max_K']:.6g} K; energy closure={row['discrete_energy_closure_relative']:.3g}",flush=True)
    comparison = score(work/'reference/ref.gf',work/'time_fine/case118.gf',probe=17)
    accurate = ['time_fine']+[f't{t:g}' for t in TIMES[:-1]]
    checks = {
        'series_truncation':max(tail.values())<1e-8,
        'reference_interpolation':refs['reference']['error']['max_K']<REFERENCE_LIMIT_K,
        'reference_refinement':refs['reference_fine']['error']['max_K']<refs['reference']['error']['max_K'],
        'reference_ascii':all(r['ascii_series'] for r in refs.values()),
        'physical_solver_and_steps':all(r['physical']['ok'] and r['diag']['converged'] and r['diag']['nonfinite_nodes']==0
                                        and r['diag']['steps']==round(r['t_s']/r['dt_s']) for r in rows.values()),
        'output_series':all(r['ascii_series'] for r in rows.values()),
        'five_times_within_budget':all(rows[n]['error']['max_K']<=FIELD_LIMIT_K for n in accurate),
        'mesh_refinement_reduces_error':rows['space_fine']['error']['max_K']<rows['baseline']['error']['max_K'],
        'p_refinement_reduces_error':rows['p2']['error']['max_K']<rows['baseline']['error']['max_K'],
        'time_refinement_reduces_error':rows['time_fine']['error']['max_K']<rows['time_coarse']['error']['max_K'],
        'energy_balance_every_configuration':all(r['discrete_energy_closure_relative']<1e-7 and r['max_step_energy_closure_relative']<1e-7 and
                                                0<r['stored_energy_J']<INITIAL_ENERGY_J and r['convective_loss_J']>0
                                                for r in rows.values()),
        'energy_and_power_accuracy':all(rows[n]['stored_energy_relative_error']<.005 and rows[n]['power_relative_error']<.01 for n in accurate),
        'symmetry':all(r['symmetry_max_K']<1e-6 for r in rows.values()),
        'final_GF_comparison':comparison.max<FIELD_LIMIT_K and comparison.missed==0,
        'zz_available':all(rows[n]['zz']['status'] in ('satisfied','needs_refinement') for n in ('baseline','p2')),
    }
    return {'case':'case118','kind':'offline_fixed_DSL_validation','llm_calls':0,'samples':len(POINTS),
            'reference_kind':'independent_Robin_eigenfunction_product','field_limit_K':FIELD_LIMIT_K,
            'reference_limit_K':REFERENCE_LIMIT_K,'initial_energy_J':float(INITIAL_ENERGY_J),
            'series_change_K':tail,'references':refs,'rounds':rows,'final_comparison':asdict(comparison),
            'checks':checks,'passed':all(checks.values())}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT/'out').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='case118_',dir=ROOT/'out'))
    print(f'Artifacts: {work}',flush=True)
    result = verify(work)
    save(work/'verification.json',result)
    if result['passed']:
        from scripts.prepare_references import install_reference
        base,fine = result['references']['reference'],result['references']['reference_fine']
        install_reference(118,work/'reference_fine',base['error']['max_K'],fine['error']['max_K'],
                          base['ascii_series'] and fine['ascii_series'])
    for check,passed in result['checks'].items():
        print(f"{'PASS' if passed else 'FAIL'} {check}")
    print(f'Report: {work / "verification.json"}')
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
