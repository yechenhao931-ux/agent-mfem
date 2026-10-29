"""NAFEMS T3: verify formula-driven boundaries against an independent sine series."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from agent_mfem.dsl import HeatDSL
from agent_mfem.diagnose import phys_check
from agent_mfem.runner import probe_dsl
from agent_mfem.probe import probe_field


def analytic_temperature(x,t=32.,terms=2048):
    x = np.atleast_1d(x)
    n = np.arange(1,terms+1,dtype=float)
    alpha,omega,L = 35/(7200*440.5),np.pi/40,.1
    a = alpha*(n*np.pi/L)**2
    coefficients = -100*omega*2*(-1.)**(n+1)/(n*np.pi)
    coefficients *= (a*np.cos(omega*t)+omega*np.sin(omega*t)-a*np.exp(-a*t))/(a*a+omega*omega)
    return 100*x/L*np.sin(omega*t)+np.sum(coefficients[:,None]*np.sin(n[:,None]*np.pi*x[None,:]/L),axis=0)


def main():
    (ROOT/'out').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='time_boundary_',dir=ROOT/'out'))
    print(f'Artifacts: {work}',flush=True)
    points = [[x,.005,.005] for x in np.linspace(0,.1,163)]+[[.08,.005,.005]]
    exact = analytic_temperature(np.array(points)[:,0])
    series_change = float(np.max(np.abs(exact-analytic_temperature(np.array(points)[:,0],terms=4096))))
    rows = []
    for dt in (.4,.1,.025):
        raw = json.loads((ROOT/'examples/transient_heat_time_boundary_3d.json').read_text())
        raw['numerics']['time']['dt'] = dt
        raw['output']['save_every'] = max(1,round(1/dt))
        dsl = HeatDSL.model_validate(raw)
        folder = work/f'dt_{dt:g}'
        print(f'dt={dt:g}',flush=True)
        run = probe_dsl(dsl,folder,name='solve',dump_solution=True,timeout=120)
        (folder/'run_report.json').write_text(json.dumps(asdict(run),indent=2)+'\n')
        if not run.ok or not phys_check(run.diag,dsl).ok:
            raise RuntimeError(f'Simulation failed: {folder}')
        values = probe_field(folder/'time_boundary.mesh',folder/'time_boundary.gf',points)
        if any(v is None or not np.isfinite(v) for v in values):
            raise ValueError('Missing/nonfinite sample')
        row = {'dt':dt,'target_point_C':values[-1],'official_target_C':36.60,
               'analytic_target_C':float(exact[-1]),'max_error_K':float(np.max(np.abs(np.asarray(values)-exact))),
               'right_boundary_C':values[-2],'expected_boundary_C':float(100*np.sin(np.pi*32/40)),
               'converged':run.diag['converged']}
        rows.append(row)
        print(row,flush=True)
    checks = {'analytic_series_converged':series_change<1e-4,
              'time_error_decreases':rows[0]['max_error_K']>rows[1]['max_error_K']>rows[2]['max_error_K'],
              'fine_field_error':rows[-1]['max_error_K']<.05,
              'official_point':abs(rows[-1]['target_point_C']-36.60)<.05,
              'boundary_evaluated_at_final_time':all(abs(r['right_boundary_C']-r['expected_boundary_C'])<1e-5 for r in rows)}
    result = {'benchmark':'NAFEMS T3','source':'https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm',
              'llm_calls':0,'kind':'fixed_DSL_time_boundary_validation','analytic_series_change_K':series_change,
              'rounds':rows,'checks':checks,'passed':all(checks.values())}
    (work/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Report: {work / "verification.json"}')
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
