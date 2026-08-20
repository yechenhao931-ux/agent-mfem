"""Self-convergence study for a DSL case that has no closed-form solution.

Most real cases have no analytic answer, so "is the result right?" has to be
asked as "does it stop changing as the mesh is refined?". This solves one DSL at
a ladder of resolutions, takes the finest as the reference, and measures how far
each coarser solution sits from it — sampled at a shared set of physical points
(cell centres of an independent background grid, never mesh nodes) so meshes of
different resolution can be compared at all.

A well-behaved case shows the error falling by ~4x per refinement (second-order,
O(h^2), the theoretical rate for the Q1 elements this project renders). A rate
far from that is the signal worth investigating.

    python scripts/verify_selfconv.py examples/steady_heat_2d.json
    python scripts/verify_selfconv.py examples/gaussian_source_steady_2d.json --levels 5

Scope: builtin (Cartesian) meshes only — for the gmsh backend, doubling
`mesh.resolution` is not the refinement knob, so this refuses those cases rather
than report a misleading number. Transient cases refine space only, at fixed dt;
their spatial error therefore stalls once it drops below the Backward-Euler time
error, which is a real effect to keep in mind when reading the table.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL  # noqa: E402
from agent_mfem.probe import probe_field, rms_difference, sample_grid  # noqa: E402
from agent_mfem.runner import is_built, mfem_dir, probe_dsl  # noqa: E402

# The point of a self-convergence check is that the reference is much finer than
# anything compared against it; below this, the reference's own error pollutes
# the measurement and the order estimate drifts high.
_DEFAULT_LEVELS = 4
_DEFAULT_PROBE = {2: 40, 3: 16}         # sample points per axis
_MAX_ELEMENTS = 300_000                 # guard against an accidental huge finest mesh


def _plan(base: list[int], levels: int, dim: int) -> list[list[int]]:
    """The refinement ladder base·2^k, truncated so the finest stays affordable."""
    ladder = []
    for k in range(levels):
        res = [n * (2**k) for n in base]
        if math.prod(res) > _MAX_ELEMENTS:
            break
        ladder.append(res)
    return ladder


def _solve(raw: dict, res: list[int], workdir: Path, tag: str) -> tuple[Path, Path]:
    """Render+run one resolution with a solution dump; return (mesh, gf) paths."""
    d = copy.deepcopy(raw)
    d["domain"]["mesh"]["resolution"] = res
    d["output"]["name"] = tag
    dsl = HeatDSL.from_dict(d)
    report = probe_dsl(dsl, workdir, name=tag, dump_solution=True)
    if not report.ok:
        raise SystemExit(
            f"solve failed at resolution {res} (phase={report.phase}):\n"
            + (report.compile_log or report.stderr)[:600]
        )
    return workdir / f"{tag}.mesh", workdir / f"{tag}.gf"


def study(path: Path, levels: int, probe: int | None, workdir: Path) -> bool:
    raw = json.loads(path.read_text())
    dsl = HeatDSL.from_dict(raw)  # validate + fill defaults (origin, etc.)

    if dsl.domain.mesh.backend != "builtin":
        raise SystemExit(
            f"{path.name}: backend is '{dsl.domain.mesh.backend}'. Self-convergence by "
            "doubling mesh.resolution is only meaningful for the builtin Cartesian mesh."
        )

    dim = dsl.domain.dim
    base = list(dsl.domain.mesh.resolution)
    ladder = _plan(base, levels, dim)
    if len(ladder) < 3:
        raise SystemExit(
            f"only {len(ladder)} level(s) fit under {_MAX_ELEMENTS} elements starting "
            f"from {base}; need ≥3 to see a trend. Lower the DSL's base resolution."
        )

    n_probe = probe or _DEFAULT_PROBE[dim]
    pts = sample_grid(dsl.domain.size, n_probe, origin=dsl.domain.origin)
    volume = math.prod(dsl.domain.size)

    print(f"\n{'=' * 64}\n  自收敛研究 — {path.name}  ({dim}D, {dsl.problem.type})\n{'=' * 64}")
    print(f"  加密阶梯 : {' → '.join('×'.join(map(str, r)) for r in ladder)}")
    print(f"  参考解   : 最细网格 {'×'.join(map(str, ladder[-1]))} "
          f"({math.prod(ladder[-1])} 单元)")
    print(f"  探针     : {len(pts)} 点 (背景网格单元中心, 避开节点)")
    if dsl.problem.type == "transient_heat":
        print("  注意     : 瞬态仅加密空间, dt 固定 → 空间误差降到时间误差以下后会停滞")

    fields = {}
    for i, res in enumerate(ladder):
        mesh, gf = _solve(raw, res, workdir, f"lvl{i}")
        fields[tuple(res)] = probe_field(mesh, gf, pts)

    ref = fields[tuple(ladder[-1])]
    span = max(v for v in ref if v is not None) - min(v for v in ref if v is not None)
    print(f"\n  {'网格':<12}{'单元数':>10}{'离参考解 RMS':>16}{'占量程':>10}{'收敛阶':>10}")
    rows = ladder[:-1]  # everything except the reference itself
    errs = [rms_difference(fields[tuple(r)], ref, volume) for r in rows]
    for i, (res, e) in enumerate(zip(rows, errs)):
        order = f"{math.log(errs[i - 1] / e) / math.log(2):.2f}" if i else "  —"
        label = "×".join(map(str, res))
        print(f"  {label:<12}{math.prod(res):>10}{e:>16.3e}{e / span:>10.1e}{order:>10}")

    # If even the coarsest solution already matches the reference to ~machine
    # precision relative to the temperature span, the solution lies in the FE
    # space (a linear field on Q1) — there is no discretization error to converge,
    # and the "orders" above are just measuring solver residuals. Say so plainly
    # rather than report a meaningless rate.
    if errs[0] / span < 1e-9:
        print(f"\n  ⚠ 最粗网格已达机器精度 (占量程 {errs[0] / span:.1e}) — "
              "该解可被 Q1 精确表示, 无离散误差可收敛")
        print("    收敛阶在此无意义; 换一个解非分片线性的算例 (带源/曲率) 才能测阶")
        return True

    # An overall order from the coarse end, where the reference is cleanest — the
    # last row (nearest the reference) is the least trustworthy, so anchor on the
    # first two intervals when we can.
    usable = errs[: max(2, len(errs) - 1)]
    if len(usable) >= 2:
        overall = math.log(usable[0] / usable[-1]) / math.log(2) / (len(usable) - 1)
        print(f"\n  粗端平均收敛阶 ≈ {overall:.2f}   (理论 Q1 为 2.0)")
        print("  注: 最细那档最接近参考解, 收敛阶会虚高 — 以粗端为准")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="无解析解算例的网格自收敛研究")
    p.add_argument("dsl", type=Path, help="DSL JSON 文件 (builtin 后端)")
    p.add_argument("--levels", type=int, default=_DEFAULT_LEVELS,
                   help=f"加密层数 (默认 {_DEFAULT_LEVELS}); 最细网格自动限制在 {_MAX_ELEMENTS} 单元内")
    p.add_argument("--probe", type=int, default=None,
                   help="每轴探针点数 (默认 2D=40, 3D=16)")
    p.add_argument("--keep", action="store_true", help="保留中间的 .mesh/.gf 供检查")
    args = p.parse_args()

    if not is_built(mfem_dir()):
        raise SystemExit(f"MFEM 未编译: {mfem_dir()}")
    if not args.dsl.is_file():
        raise SystemExit(f"找不到文件: {args.dsl}")

    if args.keep:
        workdir = ROOT / "workspace" / f"selfconv_{args.dsl.stem}"
        workdir.mkdir(parents=True, exist_ok=True)
        study(args.dsl, args.levels, args.probe, workdir)
        print(f"\n  中间产物 → {workdir.relative_to(ROOT)}/")
    else:
        with tempfile.TemporaryDirectory(prefix="selfconv_") as tmp:
            study(args.dsl, args.levels, args.probe, Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
