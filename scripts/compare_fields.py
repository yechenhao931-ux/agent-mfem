"""Compare two solved temperature fields — an agent's against a reference.

Both sides are sampled at the same physical points, so the two runs are free to
differ in everything else: mesh topology, element type, FE order, even the code
that produced them. That is the point. case1's reference is a hand-written MFEM
program on a gmsh triangle mesh at order 2, while the agent typically emits a
Cartesian quad mesh at order 1; only a comparison in physical space can put them
side by side.

Two numbers are reported because they answer different questions. `rms` says how
wrong the field is on average and dilutes a localized mistake; `max` says how
wrong it is at its worst and catches an unresolved hot spot that rms averages
away. A run can pass one and fail the other, and that gap is itself a finding.

    python scripts/compare_fields.py case/case1 workspace/flow_out

Each argument is either a directory holding one <name>.mesh / <name>.gf pair, or
the .gf file itself. Sampling points come from the *reference* mesh's bounding
box, so a reference that covers a different domain than the agent shows up as
points the agent's mesh cannot locate, reported rather than silently dropped.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.probe import probe_field, sample_grid  # noqa: E402

# Odd on purpose — see `sample_grid`: an even count lines up with common mesh
# resolutions and drops several percent of the sample onto superconvergent nodes.
_DEFAULT_PROBE = {2: 41, 3: 17}


def _find_pair(path: Path) -> tuple[Path, Path]:
    """Resolve an argument to a (mesh, gf) pair.

    A directory is searched for a single .gf; anything else is taken as the .gf
    itself. The mesh is its same-stem sibling, which is how `dump_solution` and
    case1's reference.cpp both write them.
    """
    if path.is_dir():
        gfs = sorted(path.glob("*.gf"))
        if not gfs:
            raise SystemExit(
                f"{path} 里没有 .gf —— agent 那侧要加 --dump-solution 才会写出"
            )
        if len(gfs) > 1:
            raise SystemExit(
                f"{path} 里有多个 .gf ({', '.join(g.name for g in gfs)}), 请直接指定其中一个"
            )
        gf = gfs[0]
    else:
        gf = path
    mesh = gf.with_suffix(".mesh")
    if not mesh.exists():
        raise SystemExit(f"找不到与 {gf.name} 同名的网格 {mesh.name}")
    return mesh, gf


def _bbox(mesh: Path) -> tuple[list[float], list[float]]:
    """(origin, size) from a MFEM .mesh — the reference mesh defines the domain."""
    lines = mesh.read_text().splitlines()
    i = lines.index("vertices")
    nv, dim = int(lines[i + 1]), int(lines[i + 2])
    lo = [float("inf")] * dim
    hi = [float("-inf")] * dim
    for k in range(nv):
        for d, v in enumerate(map(float, lines[i + 3 + k].split())):
            lo[d], hi[d] = min(lo[d], v), max(hi[d], v)
    return lo, [h - l for l, h in zip(lo, hi)]


def compare(ref: Path, agent: Path, probe: int | None) -> int:
    ref_mesh, ref_gf = _find_pair(ref)
    agent_mesh, agent_gf = _find_pair(agent)
    origin, size = _bbox(ref_mesh)
    dim = len(size)
    n = probe or _DEFAULT_PROBE[dim]

    print(f"参考解   : {ref_gf}")
    print(f"agent    : {agent_gf}")
    print(f"采样域   : origin={[round(o, 6) for o in origin]} size={[round(s, 6) for s in size]}")

    pts = sample_grid(size, n, origin=origin)
    t_ref = probe_field(ref_mesh, ref_gf, pts)
    t_agent = probe_field(agent_mesh, agent_gf, pts)

    pairs = [(p, a, b) for p, a, b in zip(pts, t_agent, t_ref)
             if a is not None and b is not None]
    if not pairs:
        print("\n✖ 没有任何探针点同时落在两个网格内 —— 两者几何不重叠")
        return 1

    missed = sum(1 for a, b in zip(t_agent, t_ref) if b is not None and a is None)
    ref_vals = [b for _, _, b in pairs]
    span = max(ref_vals) - min(ref_vals)
    diffs = [(abs(a - b), p) for p, a, b in pairs]
    worst, worst_at = max(diffs, key=lambda t: t[0])
    rms = (sum(d * d for d, _ in diffs) / len(diffs)) ** 0.5

    print(f"探针点   : {len(pairs)}/{len(pts)}"
          + (f"   ⚠ {missed} 点落在 agent 网格外" if missed else ""))
    print(f"参考量程 : {span:.6g}")
    if span <= 0:
        print("\n⚠ 参考解是常数场, 无法按量程归一化, 只给绝对值")
        print(f"RMS 误差 : {rms:.4e}\nMax 误差 : {worst:.4e}")
        return 0

    print()
    print(f"RMS 误差 : {rms:.4e}   相对 {rms / span:.4%}")
    print(f"Max 误差 : {worst:.4e}   相对 {worst / span:.4%}   @ "
          + "(" + ", ".join(f"{c:.5g}" for c in worst_at) + ")")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="逐点比较两个仿真结果 (RMS + Max)")
    p.add_argument("reference", type=Path, help="参考解目录, 或其 .gf 文件")
    p.add_argument("agent", type=Path, help="agent 结果目录, 或其 .gf 文件")
    p.add_argument("--probe", type=int, default=None,
                   help="每轴探针点数 (默认 2D=40, 3D=16)")
    args = p.parse_args()
    return compare(args.reference, args.agent, args.probe)


if __name__ == "__main__":
    raise SystemExit(main())
