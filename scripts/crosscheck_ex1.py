"""T0 cross-code verification: does the rendered C++ agree with MFEM's own ex1?

ex1 solves −Δu = 1 with u = 0 on ∂Ω (`examples/ex1.cpp`: `DiffusionIntegrator(one)`
+ `DomainLFIntegrator(one)`, all external boundaries essential). The DSL expresses
exactly that problem — k=1, constant source 1, every face dirichlet 0 — so both
codes assemble the *same* discrete system. Their solutions must then agree to
solver tolerance, and any gap is a renderer bug.

That is a much sharper test than "the error is small": it needs no closed-form
solution and no convergence theory, only the fact that one discrete system has
one answer.

Making the meshes identical is the whole trick. MFEM's `inline` mesh format is a
four-line text descriptor (see `data/inline-quad.mesh`), so we hand ex1 whatever
resolution we want. ex1 then uniformly refines to at most 50000 elements
(`ex1.cpp:131`, `floor(log(50000/NE)/log(2)/dim)`), so we stay *above* its
threshold — >12500 elements in 2D, >6250 in 3D — and it uses our mesh untouched.

What this covers: mesh generation, the H1 space, DiffusionIntegrator,
DomainLFIntegrator, essential-dof extraction and elimination, FormLinearSystem /
RecoverFEMSolution. What it does NOT: ex1's boundary values are all zero and it
marks every external face at once, so *inhomogeneous* Dirichlet and the named
face → MFEM attribute mapping in `dsl/faces.py` are untested here. Those are what
the V1 analytic case is for.

Run:
    python scripts/crosscheck_ex1.py          # 2D and 3D
    python scripts/crosscheck_ex1.py --dim 2
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL  # noqa: E402
from agent_mfem.runner import is_built, mfem_dir, probe_dsl  # noqa: E402

# ex1 refines while `floor(log(50000/NE)/log(2)/dim) > 0`; above these element
# counts it leaves the mesh alone, which is what lets us dictate the resolution.
_NO_REFINE_MIN_ELEMENTS = {2: 12500, 3: 6250}

# Both codes solve the same discrete system, so every nodal value must agree —
# but only as far as the *less converged* of the two got. That bound is ex1's,
# and it is measurable rather than guessed: MFEM's CG applies rel_tol to (Br, r),
# an energy norm *squared*, so ex1's hardcoded 1e-12 buys ~1e-6 on the norm. The
# square root of its final (Br, r) is the energy-norm error of its own iterate,
# and no agreement tighter than that can be expected. Deriving the threshold
# this way also means it adapts if ex1 or the mesh changes.
_EX1_ITER_RE = re.compile(r"Iteration\s*:\s*\d+\s*\(B r, r\)\s*=\s*([0-9.eE+-]+)")

# Degrees of freedom are numbered differently on the two sides (SFC vs
# lexicographic element ordering), so nodes are matched on coordinates. The
# meshes are Cartesian with dyadic spacing, hence exactly representable; the
# rounding is only a guard against -0.0 and last-bit noise.
_COORD_DECIMALS = 10

_CASES = {
    2: ("T0_ex1_2d.json", "quad", ("nx", "ny")),
    3: ("T0_ex1_3d.json", "hex", ("nx", "ny", "nz")),
}


def _inline_mesh(path: Path, kind: str, axes: tuple[str, ...], n: int) -> None:
    """Write MFEM's four-line inline-mesh descriptor at the resolution we choose."""
    dims = "\n".join(f"{a} = {n}" for a in axes)
    sizes = "\n".join(f"s{a[1:]} = 1.0" for a in axes)
    path.write_text(f"MFEM INLINE mesh v1.0\n\ntype = {kind}\n{dims}\n{sizes}\n")


def _run_ex1(mesh: Path, workdir: Path) -> tuple[int, float]:
    """Run the stock ex1 on our mesh, leaving refined.mesh + sol.gf.

    Returns (ndofs, ex1's own energy-norm error) — the latter from the last
    (B r, r) its PCG printed, which bounds how closely anything can match it.
    """
    binary = mfem_dir() / "examples" / "ex1"
    if not binary.exists():
        raise SystemExit(
            f"MFEM's ex1 is not built at {binary}\n"
            f"  build it with:  make ex1  (in {binary.parent})"
        )
    proc = subprocess.run(
        [str(binary), "-m", str(mesh), "-o", "1", "-no-vis"],
        cwd=str(workdir), capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ex1 failed:\n{proc.stderr}")
    ndofs = next(
        int(line.split(":")[1])
        for line in proc.stdout.splitlines()
        if "finite element unknowns" in line
    )
    residuals = _EX1_ITER_RE.findall(proc.stdout)
    if not residuals:
        raise SystemExit("could not read ex1's PCG residual history")
    return ndofs, math.sqrt(float(residuals[-1]))


def _read_field(mesh: Path, gf: Path) -> dict[tuple[float, ...], float]:
    """Nodal field as {coordinate: temperature}, from MFEM's own text formats.

    Valid for H1 order 1 only, where the space's degrees of freedom *are* the
    mesh vertices in vertex order — verified here by the caller, which checks
    that every boundary node comes back as exactly zero.
    """
    lines = mesh.read_text().splitlines()
    i = lines.index("vertices")
    nv, dim = int(lines[i + 1]), int(lines[i + 2])
    coords = [
        tuple(round(float(c), _COORD_DECIMALS) for c in lines[i + 3 + k].split())
        for k in range(nv)
    ]

    body = gf.read_text().splitlines()
    start = next(k for k, ln in enumerate(body) if ln.startswith("Ordering:")) + 1
    values = [float(v) for v in body[start:] if v.strip()]
    if len(values) != nv:
        raise SystemExit(
            f"{gf.name}: {len(values)} values for {nv} vertices — not an order-1 H1 field"
        )
    assert dim == len(coords[0])
    return dict(zip(coords, values))


def check(dim: int, workdir: Path) -> bool:
    case, kind, axes = _CASES[dim]
    dsl = HeatDSL.from_dict(json.loads((ROOT / "benchmark" / "crosscheck" / case).read_text()))
    n = dsl.domain.mesh.resolution[0]

    print(f"\n{'=' * 62}\n  T0 交叉验证 — {dim}D, {'×'.join(str(r) for r in dsl.domain.mesh.resolution)}\n{'=' * 62}")

    elements = n**dim
    floor_ = _NO_REFINE_MIN_ELEMENTS[dim]
    if elements <= floor_:
        # Below this ex1 silently refines and the two codes stop solving the
        # same problem — a comparison that would look fine and mean nothing.
        print(f"  ✖ {elements} 单元 ≤ {floor_}, ex1 会自动加密, 两边不再是同一离散问题")
        return False
    print(f"  网格   : {elements} 单元 > {floor_} → ex1 不会自动加密 ✓")

    mesh = workdir / f"inline{n}.mesh"
    _inline_mesh(mesh, kind, axes, n)
    ref_ndofs, ex1_err = _run_ex1(mesh, workdir)

    report = probe_dsl(dsl, workdir, name=f"t0_{dim}d", dump_solution=True)
    if not report.ok:
        print(f"  ✖ 我们这边没跑通: phase={report.phase}")
        print((report.compile_log or report.stderr)[:800])
        return False

    # A gate, not a metric: unequal dof counts mean the two codes are not solving
    # the same discrete problem at all, so comparing temperatures would be noise.
    got_ndofs = report.diag["ndofs"]
    if ref_ndofs != got_ndofs:
        print(f"  ✖ ndofs  ex1={ref_ndofs} agent={got_ndofs} ← 不是同一离散问题, 比较无意义")
        return False
    print(f"  自由度 : {ref_ndofs} 两边相等 ✓   (agent 迭代 {report.diag['iterations']} 步)")
    print(workdir / "refined.mesh")
    ref = _read_field(workdir / "refined.mesh", workdir / "sol.gf")
    out = dsl.output.name
    got = _read_field(workdir / f"{out}.mesh", workdir / f"{out}.gf")

    missing = ref.keys() - got.keys()
    if missing:
        print(f"  ✖ {len(missing)} 个 ex1 节点在我们的网格里找不到, 例: {sorted(missing)[:3]}")
        return False

    # Guards the dof-index == vertex-index assumption `_read_field` relies on:
    # ex1 pins u=0 on the whole boundary, so a mis-ordered read shows up at once.
    stray = max((abs(v) for c, v in ref.items() if 0.0 in c or 1.0 in c), default=0.0)
    if stray > 1e-30:
        print(f"  ✖ ex1 边界节点非零(max {stray:.2e}) — .gf 与顶点顺序假设不成立")
        return False

    diffs = {c: abs(ref[c] - got[c]) for c in ref}
    worst = max(diffs, key=diffs.get)
    span = max(ref.values()) - min(ref.values())

    print(f"  逐节点 : 比较 {len(diffs)} 个节点 (按坐标配对), 温度量程 {span:.6g}")
    print(f"           最大偏差 {diffs[worst]:.3e} @ {worst}   (占量程 {diffs[worst] / span:.2e})")
    print(f"           ex1 自身能量范数误差 {ex1_err:.3e}  ← 判据由它导出, 不是拍的")

    ok = diffs[worst] < ex1_err
    print(f"\n  {'✓' if ok else '✖'} 全场逐节点一致 "
          f"({diffs[worst]:.3e} {'<' if ok else '≥'} {ex1_err:.3e})")
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description="与 MFEM 官方 ex1 交叉验证渲染器")
    p.add_argument("--dim", type=int, choices=(2, 3), action="append",
                   help="只跑某个维度(可重复); 默认 2D + 3D")
    args = p.parse_args()

    if not is_built(mfem_dir()):
        raise SystemExit(f"MFEM 未编译: {mfem_dir()}")

    dims = args.dim or [2, 3]
    with tempfile.TemporaryDirectory(prefix="crosscheck_") as tmp:
        results = {d: check(d, Path(tmp)) for d in dims}

    print(f"\n{'=' * 62}")
    for d, ok in results.items():
        print(f"  {d}D : {'PASS ✓' if ok else 'FAIL ✖'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
