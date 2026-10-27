"""Read a solved temperature field at arbitrary physical coordinates.

The DIAG block reports only aggregates (`T_min`/`T_max`/`T_mean`) and the `.gf`
dump only nodal values, but a finite element solution is a *function*:

    u_h(x) = sum_i  u_i * phi_i(x)

Evaluating it away from the nodes means locating the element containing x,
inverting that element's isoparametric map, and summing shape functions there.
`tools/probe_field.cpp` delegates all of that to MFEM; this module compiles it on
first use and hands back plain Python floats.

Why this exists: most benchmark cases have no closed-form solution, so their
error has to be measured against another *numerical* solution — usually on a
different mesh, where nodal comparison is meaningless. Sampling both fields at
the same physical points sidesteps mesh-to-mesh transfer entirely.

    from agent_mfem.probe import probe_field, sample_grid

    pts = sample_grid([1.0, 1.0], 32)          # cell centres, never mesh nodes
    T   = probe_field(workdir / "sol.mesh", workdir / "sol.gf", pts)

Note on point placement: do NOT sample at mesh nodes. Nodal values are
superconvergent — more accurate there than inside the elements — so a node-aligned
sample systematically understates the error and inflates measured convergence
rates. `sample_grid` returns cell centres of an independent background grid,
which cannot coincide with the nodes of any 2^k-resolution mesh.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Sequence

from agent_mfem.runner import compile_cpp, is_built, mfem_dir

_SOURCE = Path(__file__).resolve().parent.parent / "tools" / "probe_field.cpp"
_BINARY = _SOURCE.with_suffix("")


def _ensure_built() -> Path:
    """Compile the helper if missing or older than its source; return the binary."""
    if _BINARY.exists() and _BINARY.stat().st_mtime >= _SOURCE.stat().st_mtime:
        return _BINARY
    if not is_built(mfem_dir()):
        raise RuntimeError(f"MFEM is not built at {mfem_dir()}; cannot build probe_field")
    ok, log, binary = compile_cpp(_SOURCE)
    if not ok:
        raise RuntimeError(f"failed to build {_SOURCE.name}:\n{log}")
    return binary


def probe_field(
    mesh: str | Path, gf: str | Path, points: Sequence[Sequence[float]], *, timeout: float | None = None
) -> list[float | None]:
    """Temperatures at `points`, or None where a point lies outside the mesh.

    `mesh`/`gf` are the pair written by `render(..., dump_solution=True)`, or by
    any other MFEM program — the formats are MFEM's own, so a reference code's
    output can be probed with exactly this call.
    """
    if not points:
        return []
    binary = _ensure_built()
    payload = "\n".join(" ".join(repr(float(c)) for c in p) for p in points)

    proc = subprocess.run(
        [str(binary), "-m", str(mesh), "-g", str(gf)],
        input=payload, capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"probe_field failed:\n{proc.stderr}")

    out = json.loads(proc.stdout)
    if out["npts"] != len(points):
        raise RuntimeError(
            f"asked for {len(points)} points but the mesh is {out['dim']}D "
            f"and parsed {out['npts']} — coordinate count mismatch"
        )
    return out["values"]


def sample_grid(
    size: Sequence[float], n: int, *, origin: Sequence[float] | None = None
) -> list[tuple[float, ...]]:
    """Cell centres of an n-per-axis background grid over a box domain.

    The half-offset keeps the sample off mesh nodes, where finite element values
    are superconvergent — sampling there would flatter whichever solution owns
    the node and understate the error. The offset alone is not enough, though:
    a centre at (i+0.5)/n coincides with a node at j/m whenever (2i+1)m = 2jn,
    which for n=40 against a 32-cell mesh happens 8 times per axis (4% of the
    points in 2D). Keeping n **odd** forces n | (2i+1) at any such coincidence,
    which admits only i = (n-1)/2 — one point per axis, wherever the mesh lands.
    Hence the odd defaults in `_DEFAULT_PROBE`; pass an odd `n` for the same
    reason if you override it.

    Returns n**dim points.
    """
    org = list(origin) if origin is not None else [0.0] * len(size)
    axes = [[o + (i + 0.5) * s / n for i in range(n)] for o, s in zip(org, size)]

    pts: list[tuple[float, ...]] = [()]
    for axis in axes:  # cartesian product, last axis varying fastest
        pts = [p + (v,) for p in pts for v in axis]
    return pts


def rms_difference(a: Sequence[float | None], b: Sequence[float | None], volume: float) -> float:
    """Discrete L2 norm of a-b over a uniform sample: sqrt(|omega|/N * sum d^2).

    This is the midpoint rule, so it approximates the true L2 norm to O(h_sample^2)
    — refine the sample grid until the number stops moving. Points either field
    could not locate are dropped, and the volume is scaled by the survivors so the
    result stays a density rather than shrinking with the sample.
    """
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        raise ValueError("no points were located in both fields")
    total = sum((x - y) ** 2 for x, y in pairs)
    return (volume * total / len(pairs)) ** 0.5
