"""Offline checks of timed flux energy and Robin matrix updates, without an LLM."""
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL
from agent_mfem.probe import probe_field
from agent_mfem.runner import probe_dsl


def model(dim=2):
    return {
        'problem': {'type': 'transient_heat'},
        'domain': {'dim': dim, 'shape': 'rectangle' if dim == 2 else 'box',
                   'size': [1.] * dim,
                   'mesh': {'element': 'quad' if dim == 2 else 'hex', 'resolution': [2] * dim}},
        'physics': {'material': {'conductivity': 1, 'density': 2, 'specific_heat': 3},
                    'initial_temperature': 20, 'boundary': {}},
        'numerics': {'fem': {'order': 1}, 'time': {'t_end': .3, 'dt': .1},
                     'solver': {'tol': 1e-12, 'max_iter': 1000}},
        'output': {'name': 'time_load', 'save_every': 1},
    }


def faces(dim):
    return ('left', 'right', 'bottom', 'top') + (('front', 'back') if dim == 3 else ())


def robin_reference(frozen=False):
    """Independent Q1 Galerkin/BE solve: 2x2 unit-square cells, all faces Robin.

    Exact one-dimensional element matrices are assembled in NumPy, then combined
    with tensor products; this does not use MFEM's renderer or matrix assembly.
    Node ordering is (y, x). h(t)=1+2t and ambient=0; rho*c=6, k=1.
    """
    mass = np.zeros((3, 3))
    stiffness = np.zeros((3, 3))
    for i in range(2):
        mass[i:i+2, i:i+2] += .5 / 6 * np.array([[2., 1.], [1., 2.]])
        stiffness[i:i+2, i:i+2] += 2 * np.array([[1., -1.], [-1., 1.]])
    ends = np.diag([1., 0., 1.])
    M = 6 * np.kron(mass, mass)
    K = np.kron(mass, stiffness) + np.kron(stiffness, mass)
    B = np.kron(ends, mass) + np.kron(mass, ends)
    values = np.full(9, 20.)
    for n in range(1, 4):
        h = 1. if frozen else 1 + 2 * n * .1
        values = np.linalg.solve(M + .1 * (K + h * B), M @ values)
    return values


def verification_cases():
    for dim in (2, 3):
        raw = model(dim)
        raw['physics']['boundary'] = {'left': {'type': 'neumann', 'flux': {'expression': '-(2+4*t)'}}}
        # Gauss-Legendre integration in every cell gives an exact Q1 volume mean.
        axis = [(i + .5 + sign / (2*np.sqrt(3))) / 2 for i in range(2) for sign in (-1, 1)]
        points = list(product(axis, repeat=dim))
        yield f'flux_{dim}d', raw, points, 'mean', 20 + .1 * sum(2+4*n*.1 for n in range(1, 4)) / 6

    raw = model()
    raw['physics']['boundary'] = {f: {'type': 'convection', 'h': {'expression': '1+2*t'}, 't_inf': 0}
                                   for f in faces(2)}
    points = [[x, y] for y in (0, .5, 1) for x in (0, .5, 1)]
    yield 'robin_matrix', raw, points, 'field', robin_reference()

    for dim, h in ((2, 2), (3, {'expression': '2+3*t'})):
        raw = model(dim)
        raw['numerics']['fem']['order'] = 2
        raw['physics']['source'] = {'type': 'constant', 'value': 12}
        raw['physics']['boundary'] = {f: {'type': 'convection', 'h': h,
                                        't_inf': {'expression': '20+2*t'}} for f in faces(dim)}
        raw['physics']['boundary']['left'] = {'type': 'dirichlet', 'temperature': {'expression': '20+2*t'}}
        yield f'lift_robin_{dim}d', raw, [[.17]*dim, [.43]*dim, [.81]*dim], 'field', 20.6


def main():
    (ROOT/'out').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='time_load_verification_', dir=ROOT/'out'))
    rows = []
    for name, raw, points, kind, expected in verification_cases():
        folder = work/name
        run = probe_dsl(HeatDSL.model_validate(raw), folder, name='solve', dump_solution=True,
                        estimate_error=True, timeout=60)
        (folder/'run_report.json').write_text(json.dumps(asdict(run), indent=2)+'\n')
        if not run.ok:
            raise RuntimeError(run.compile_log + run.stderr)
        values = np.asarray(probe_field(folder/'time_load.mesh', folder/'time_load.gf', points), dtype=float)
        error = float(abs(np.mean(values)-expected) if kind == 'mean' else np.max(np.abs(values-expected)))
        row = {'case': name, 'comparison': kind, 'max_error_K': error,
               'converged': run.diag['converged'], 'nonfinite_nodes': run.diag['nonfinite_nodes'],
               'passed': error < 1e-6 and run.diag['converged'] and run.diag['nonfinite_nodes'] == 0}
        rows.append(row)
        print(row, flush=True)
    report = {'kind': 'fixed_DSL_time_boundary_load_validation', 'llm_calls': 0,
              'rows': rows, 'frozen_h_reference_gap_K': float(np.max(np.abs(robin_reference()-robin_reference(True)))),
              'passed': all(row['passed'] for row in rows)}
    path = work/'verification.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(f'Report: {path}', flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
