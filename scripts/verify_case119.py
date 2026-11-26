"""LaTeX NAFEMS T3 case: independent reference export, time study and NL semantics."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL,TimeExpression
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp,probe_dsl
from scripts.case119_reference import LENGTHS,OMEGA,temperatures
from scripts.compare_fields import score,_find_pair,_read_meta
from scripts.verify_case116 import export_check

CASE = ROOT/'case/case119'
SOURCE = 'https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm'
TIMES = (1.,8.,20.,32.)
POINTS = [(x,y,z) for y,z in ((.001,.002),(.005,.005),(.009,.008))
          for x in (.1*(np.arange(257)+.5)/257)] + [(0,.005,.005),(.1,.005,.005),(.08,.005,.005)]
REFERENCE_LIMIT_K = .001


def initial_dsl():
    return HeatDSL.model_validate_json((ROOT/'examples/transient_heat_time_boundary_3d.json').read_text())


def check_semantics(dsl):
    """External benchmark checks; never sent to the Agent or used to patch it.

    Profile equivalence is checked at 65 time samples, not symbolically proved.
    Mesh, FE order and solver settings are intentionally left to the Agent.
    """
    b = dsl.physics.boundary
    right = b['right']
    material = dsl.physics.material
    checks = {
        'transient':dsl.problem.type=='transient_heat',
        'geometry':dsl.domain.dim==3 and np.allclose(dsl.domain.size,LENGTHS,rtol=0,atol=1e-12)
                   and dsl.domain.origin==[0.,0.,0.] and not dsl.domain.voids,
        'material':not dsl.physics.regions and material is not None and
                   material.conductivity==35 and material.density==7200 and material.specific_heat==440.5,
        'initial_temperature':dsl.physics.initial_temperature==0,
        'no_sources':dsl.physics.source.type=='constant' and dsl.physics.source.value==0
                     and not dsl.physics.surface_sources,
        'left_boundary':b['left'].type=='dirichlet' and b['left'].temperature==0,
        'right_formula':right.type=='dirichlet' and isinstance(right.temperature,TimeExpression)
                        and all(abs(right.temperature.evaluate(t)-100*np.sin(OMEGA*t))<1e-8
                                for t in np.linspace(0,32,65)),
        'insulated_sides':all(b[f].type=='neumann' and b[f].flux==0 for f in ('front','back','bottom','top')),
        'time':dsl.numerics.time is not None and dsl.numerics.time.t_end==32
               and dsl.numerics.time.dt==.1 and dsl.numerics.time.scheme=='backward_euler',
        'save_interval':dsl.output.save_every==10,
    }
    return {'checks':checks,'passed':all(checks.values())}


def sample(folder,stem):
    values = probe_field(folder/f'{stem}.mesh',folder/f'{stem}.gf',POINTS)
    if any(v is None or not np.isfinite(v) for v in values):
        raise ValueError('Missing/nonfinite sample: '+str(folder))
    return np.asarray(values)


def check_run(folder):
    """Read-only final-field/semantic acceptance; no model calls or re-solving.

    Dense axial samples matter here: a 17^3 grid can miss a boundary-layer peak.
    This acceptance does not assess the flow status or claim spatial ZZ passed.
    """
    dsl = HeatDSL.model_validate_json((folder/'healed.json').read_text())
    mesh,gf = _find_pair(folder)
    meta = _read_meta(gf) or {}
    if meta.get('problem')!='transient_heat' or float(meta.get('t_end','nan'))!=32:
        raise ValueError('case119 candidate must declare transient_heat at 32 s')
    from scripts.prepare_references import validate_files
    validate_files(CASE,119,32.)
    values,reference = sample(folder,gf.stem),sample(CASE,'ref')
    maximum,span = float(np.max(np.abs(values-reference))),float(np.ptp(reference))
    semantic = check_semantics(dsl)
    output_ok = export_check(folder,(0,1,8,20,32))
    relative = maximum/span
    return {'semantics':semantic,'dense_samples':len(POINTS),'dense_max_GF_error_K':maximum,
            'dense_reference_span_K':span,'dense_max_GF_relative':relative,'dense_pass_2pct':relative<=.02,
            'dense_max_analytic_error_K':float(np.max(np.abs(values-temperatures(POINTS)))),
            'target_C':float(values[-1]),'analytic_target_C':float(temperatures([POINTS[-1]])[0]),
            'final_right_C':float(values[-2]),'output_series_checked':output_ok,
            'passed':semantic['passed'] and relative<=.02 and output_ok,
            'scope':'external_semantic_and_final_field_check_not_flow_or_ZZ_acceptance'}


def export_reference(work,exact):
    source = work/'reference_export.cpp'
    shutil.copy2(CASE/'reference.cpp',source)
    ok,log,binary = compile_cpp(source)
    (work/'reference_compile.log').write_text(log)
    if not ok:
        raise RuntimeError(log)
    rows = {}
    for name,scale in (('reference',1),('reference_fine',2)):
        folder = work/name
        folder.mkdir()
        proc = subprocess.run([str(binary),str(scale)],cwd=folder,capture_output=True,text=True,timeout=60)
        (folder/'stdout.log').write_text(proc.stdout)
        (folder/'stderr.log').write_text(proc.stderr)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        maximum = float(np.max(np.abs(sample(folder,'ref')-exact)))
        rows[name] = {'error':{'max_K':maximum},'ascii_series':export_check(folder,TIMES if scale==1 else (32,))}
        print(f'{name}: Max analytic interpolation error {maximum:g} K',flush=True)
    return rows


def verify(work):
    exact = temperatures(POINTS)
    refs = export_reference(work,exact)
    rows = []
    for dt in (.4,.1,.025):
        raw = initial_dsl().normalized()
        raw['numerics']['time']['dt'] = dt
        raw['output']['save_every'] = max(1,round(1/dt))
        dsl = HeatDSL.model_validate(raw)
        folder = work/f'dt_{dt:g}'
        run = probe_dsl(dsl,folder,name='solve',dump_solution=True,estimate_error=True,timeout=120)
        (folder/'run_report.json').write_text(json.dumps(asdict(run),indent=2)+'\n')
        if not run.ok:
            raise RuntimeError(run.compile_log+run.stderr)
        values = sample(folder,'time_boundary')
        comparison = score(work/'reference/ref.gf',folder/'time_boundary.gf',probe=17)
        row = {'dt_s':dt,'max_analytic_error_K':float(np.max(np.abs(values-exact))),
               'rms_analytic_error_K':float(np.sqrt(np.mean((values-exact)**2))),
               'target_C':float(values[-1]),'final_boundary_C':float(values[-2]),
               'physical':asdict(phys_check(run.diag,dsl)), 'diag':run.diag,
               'gf_score':{**asdict(comparison),'rel_max':comparison.rel_max},
               'ascii_series':export_check(folder,(0,32))}
        rows.append(row)
        print(f'dt={dt:g}: Max={row["max_analytic_error_K"]:g} K; target={values[-1]:.8f} C',flush=True)
    tail = float(np.max(np.abs(exact-temperatures(POINTS,terms=4096))))
    fine = rows[-1]
    checks = {
        'series_truncation':tail<1e-4,
        'reference_interpolation':refs['reference']['error']['max_K']<REFERENCE_LIMIT_K,
        'reference_refinement':refs['reference_fine']['error']['max_K']<refs['reference']['error']['max_K'],
        'reference_series':all(r['ascii_series'] for r in refs.values()),
        'physical_solve':all(r['physical']['ok'] and r['diag']['converged'] and r['diag']['nonfinite_nodes']==0 for r in rows),
        'time_refinement':rows[0]['max_analytic_error_K']>rows[1]['max_analytic_error_K']>fine['max_analytic_error_K'],
        'fine_field':fine['max_analytic_error_K']<.05,
        'official_target':abs(fine['target_C']-36.60)<.05,
        'right_final_value':all(abs(r['final_boundary_C']-100*np.sin(OMEGA*32))<1e-6 for r in rows),
        'GF_comparison':fine['gf_score']['max']<.05 and fine['gf_score']['missed']==0,
        'output_series':all(r['ascii_series'] for r in rows),
        'fixture_semantics':check_semantics(initial_dsl())['passed'],
    }
    return {'case':'case119','source':SOURCE,'kind':'offline_fixed_DSL_verification','llm_calls':0,
            'samples':len(POINTS),'reference_limit_K':REFERENCE_LIMIT_K,'series_change_K':tail,
            'analytic_target_C':float(exact[-1]),'official_target_C':36.60,
            'references':refs,'rounds':rows,'checks':checks,'passed':all(checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dsl',type=Path,help='only check a saved DSL against the NL physical requirements')
    mode.add_argument('--run',type=Path,help='read-only: check one saved run with dense axial samples and NL semantics')
    args = parser.parse_args()
    if args.dsl or args.run:
        result = check_run(args.run) if args.run else check_semantics(HeatDSL.model_validate_json(args.dsl.read_text()))
        print(json.dumps(result,indent=2))
        return 0 if result['passed'] else 1
    (ROOT/'out').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='case119_',dir=ROOT/'out'))
    print(f'Artifacts: {work}',flush=True)
    result = verify(work)
    (work/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['passed']:
        from scripts.prepare_references import install_reference
        base,fine = result['references']['reference'],result['references']['reference_fine']
        install_reference(119,work/'reference_fine',base['error']['max_K'],fine['error']['max_K'],
                          base['ascii_series'] and fine['ascii_series'])
    print(json.dumps(result['checks'],indent=2))
    print(f'Report: {work / "verification.json"}')
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
