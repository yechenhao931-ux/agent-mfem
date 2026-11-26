"""Rebuild/check the frozen case117/118/119 reference bundles without LLM or candidate solves.

The final GF, matching mesh, physical timestamp and provenance manifest form one
bundle. Full numerical experiments remain in verify_case117/118.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from agent_mfem.probe import probe_field
from scripts.compare_fields import _read_meta

FILES = ('ref.mesh','ref.gf','ref.meta')


def specification(number):
    if number==117:
        from scripts import verify_case117 as verify
        from scripts.case117_reference import temperatures
        return {'t_end':10.,'limit_K':.1,'lengths':[.01,.04,.04],
                'method':'independent_finite_domain_heat_kernel_with_time_quadrature',
                'source_url':'https://doi.org/10.1016/j.ijheatmasstransfer.2011.02.014',
                'points':verify.POINTS,'temperatures':temperatures,'verify':verify}
    if number==118:
        from scripts import verify_case118 as verify
        from scripts.case118_reference import temperatures
        return {'t_end':120.,'limit_K':.001,'lengths':[.06,.04,.02],
                'method':'independent_Robin_eigenfunction_product',
                'source_url':'https://doi.org/10.1080/10407790190053761',
                'points':verify.POINTS,'temperatures':temperatures,'verify':verify}
    if number==119:
        from scripts import verify_case119 as verify
        from scripts.case119_reference import temperatures
        return {'t_end':32.,'limit_K':.001,'lengths':[.1,.01,.01],
                'method':'complex_harmonic_plus_decaying_sine_modes_checked_against_real_lift_series',
                'source_url':verify.SOURCE,'parameter_origin':'NAFEMS_T3_physics_extruded_to_3D_project_selected_discretization',
                'points':verify.POINTS,'temperatures':temperatures,'verify':verify}
    raise ValueError('Supported cases: 117, 118, 119')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_files(folder,number,t_end):
    """Cheap structural/hash checks before compiling or sampling anything."""
    for filename in FILES:
        if not (folder/filename).is_file() or (folder/filename).stat().st_size==0:
            raise ValueError(f'{folder}: missing/empty {filename}; rebuild the reference bundle')
    meta = _read_meta(folder/'ref.gf') or {}
    actual_time = float(meta.get('t_end','nan'))
    if meta.get('problem')!='transient_heat' or not math.isfinite(actual_time) or not math.isclose(actual_time,t_end,rel_tol=0,abs_tol=1e-10):
        raise ValueError(f'{folder}: ref.meta must declare transient_heat at t_end={t_end:g}')
    manifest = folder/'reference.json'
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if not isinstance(info,dict) or not isinstance(info.get('files'),dict):
            raise ValueError(f'{manifest}: invalid manifest object/files')
        if (info.get('schema_version')!=1 or info.get('case')!=f'case{number}'
                or info.get('problem')!='transient_heat' or info.get('t_end_s')!=t_end):
            raise ValueError(f'{manifest}: incompatible case/time/schema')
        for filename in FILES:
            expected = info.get('files',{}).get(filename,{})
            path = folder/filename
            if not isinstance(expected,dict) or expected.get('sha256')!=digest(path) or expected.get('bytes')!=path.stat().st_size:
                raise ValueError(f'{manifest}: {filename} checksum/size mismatch')


def check(folder,number,spec,require_manifest=True):
    if require_manifest and not (folder/'reference.json').is_file():
        raise ValueError(f'{folder}: missing reference.json; rebuild the reference bundle')
    validate_files(folder,number,spec['t_end'])
    points = spec['points']
    values = probe_field(folder/'ref.mesh',folder/'ref.gf',points,timeout=120)
    if len(values)!=len(points) or any(v is None or not math.isfinite(v) for v in values):
        raise ValueError(f'{folder}: reference field has missing/nonfinite samples')
    exact = spec['temperatures'](points,spec['t_end'])
    delta = np.asarray(values)-exact
    maximum = float(np.max(np.abs(delta)))
    if not np.isfinite(delta).all() or maximum>spec['limit_K']:
        raise ValueError(f'{folder}: analytic reference error {maximum:g} K exceeds {spec["limit_K"]:g} K')
    return {'samples':len(points),'max_K':maximum,'rms_K':float(np.sqrt(np.mean(delta**2))),
            'limit_K':spec['limit_K'],'passed':True}


def prepare(number):
    spec = specification(number)
    module = spec['verify']
    (ROOT/'out').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'prepare_case{number}_',dir=ROOT/'out'))
    print(f'case{number} reference build: {work}',flush=True)
    exact = spec['temperatures'](spec['points'],spec['t_end'])
    # Only rebuild analytic reference exports; do not invoke candidate PDE solves.
    if number==117:
        base = module.export_reference(work,exact)
        fine = module.export_reference(work,exact,refined=True)
        base_error,fine_error = base['export_error']['max_K'],fine['export_error']['max_K']
        ascii_ok = base['ascii_series'] and fine['ascii_series']
    else:
        exported = module.export_reference(work,exact)
        base,fine = exported['reference'],exported['reference_fine']
        base_error,fine_error = base['error']['max_K'],fine['error']['max_K']
        ascii_ok = base['ascii_series'] and fine['ascii_series']
    return install_reference(number,work/'reference_fine',base_error,fine_error,ascii_ok)


def install_reference(number,built,base_error,fine_error,ascii_ok):
    """Install only verified pairs; shared by reference-only and full validation."""
    destination = ROOT/f'case/case{number}'
    manifest = reference_manifest(number,built,base_error,fine_error,ascii_ok)
    for name in FILES:
        shutil.copy2(built/name,destination/name)
    (destination/'reference.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    return check(destination,number,specification(number))


def reference_manifest(number,built,base_error,fine_error,ascii_ok):
    spec = specification(number)
    if not ascii_ok or not fine_error<base_error:
        raise ValueError(f'case{number}: reference refinement or ASCII export failed')
    validation = check(built,number,spec,require_manifest=False)
    if not math.isclose(validation['max_K'], fine_error, rel_tol=1e-6, abs_tol=1e-10):
        raise ValueError(f'case{number}: selected field does not match the verified fine export')
    source_files = [f'case/case{number}/reference.cpp',f'scripts/case{number}_reference.py',
                    f'scripts/verify_case{number}.py','scripts/prepare_references.py']
    return {'schema_version':1,'case':f'case{number}','problem':'transient_heat',
                't_end_s':spec['t_end'],'dimension':3,'domain_size_m':spec['lengths'],
                'units':{'coordinates':'m','temperature':'degC','temperature_error':'K'},
                'reference_method':spec['method'],'source_url':spec['source_url'],
                'parameter_origin':spec.get('parameter_origin','project_selected_adaptation_not_published_numeric_table'),
                'field_format':'MFEM H1 order 2','export_level':'fine','llm_calls':0,
                'files':{name:{'sha256':digest(built/name),'bytes':(built/name).stat().st_size} for name in FILES},
                'source_sha256':{name:digest(ROOT/name) for name in source_files},
                'validation':validation,'refinement':{'base_max_K':base_error,'fine_max_K':fine_error,'passed':True},
                'rebuild_command':f'venv/bin/python scripts/prepare_references.py --case {number}',
                'check_command':f'venv/bin/python scripts/prepare_references.py --case {number} --check-only'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=int,choices=(117,118,119),action='append',help='default: 117 and 118; select 119 explicitly')
    parser.add_argument('--check-only',action='store_true',help='read-only: verify files, hashes, time and analytic field')
    args = parser.parse_args()
    for number in dict.fromkeys(args.case or (117,118)):
        try:
            result = (check(ROOT/f'case/case{number}',number,specification(number)) if args.check_only else prepare(number))
        except (OSError,ValueError,RuntimeError) as exc:
            parser.exit(1,f'case{number}: FAIL {exc}\n')
        print(f"case{number}: PASS Max={result['max_K']:.9g} K ({result['samples']} points)",flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
