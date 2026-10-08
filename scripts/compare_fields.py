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
box. If the point-location masks differ in either direction, comparison fails:
extra solid inside a reference cavity must not be silently dropped or pass.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.probe import probe_field, sample_grid  # noqa: E402

# Odd on purpose — see `sample_grid`: an even count lines up with common mesh
# resolutions and drops several percent of the sample onto superconvergent nodes.
_DEFAULT_PROBE = {2: 41, 3: 17}


class FieldCoverageMismatch(ValueError):
    """Both fields were sampled, but their solid-domain masks disagree."""


@dataclass
class Score:
    """One agent run measured against one reference, in kelvin.

    `span` is the reference's own temperature range over the located points, so
    `rms / span` and `max / span` are comparable across runs of the same case.
    """

    rms: float
    max: float
    at: tuple[float, ...]
    span: float
    located: int
    probed: int
    missed: int
    origin: list[float]
    size: list[float]
    # Physical time both fields represent, when transient runs declared it (see
    # `_time_guard`); None for steady runs, which carry no time.
    sampling_time: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def rel_max(self) -> float:
        return self.max / self.span if self.span > 0 else float("nan")

    @property
    def rel_rms(self) -> float:
        return self.rms / self.span if self.span > 0 else float("nan")


def _read_meta(gf: Path) -> dict[str, str] | None:
    """The `<stem>.meta` sidecar `dump_solution` writes next to a .gf, or None."""
    m = gf.with_suffix(".meta")
    if not m.is_file():
        return None
    out: dict[str, str] = {}
    for ln in m.read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _time_guard(ref_gf: Path, agent_gf: Path) -> tuple[str | None, list[str]]:
    """Refuse to score two transient runs that represent different physical times.

    A `.gf` carries no timestamp, so comparing a t=1.0 field against a t=2.0 one
    would silently return a meaningless number. The `.meta` sidecar closes that:
    when both sides declare a transient `t_end` and the two disagree, this raises;
    when only one side declares it, it warns rather than blocks (the other side is
    a legacy or hand-written dump); steady runs carry no time and pass untouched.
    """
    def t_end(gf: Path) -> float | None:
        m = _read_meta(gf)
        if m and m.get("problem") == "transient_heat" and "t_end" in m:
            return float(m["t_end"])
        return None

    tr, ta = t_end(ref_gf), t_end(agent_gf)
    if tr is not None and ta is not None:
        if abs(tr - ta) > 1e-6 * max(1.0, abs(tr)):
            raise ValueError(
                f"两侧瞬态终时不一致: 参考 t_end={tr:g}, agent t_end={ta:g} —— "
                "在不同物理时刻比较无意义, 拒绝打分"
            )
        return f"{tr:g}", []
    if tr is not None or ta is not None:
        side = "参考" if tr is not None else "agent"
        t = tr if tr is not None else ta
        return None, [f"⚠ 仅 {side} 侧声明瞬态终时 t_end={t:g}, 另一侧无 .meta, 未校验时刻一致"]
    return None, []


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


def score(ref: Path, agent: Path, probe: int | None = None) -> Score:
    """Sample both fields on the reference's bounding box and measure the gap.

    Raises ValueError if point-location masks differ (extra or missing solid),
    or if no point lands inside either mesh. Matching masks are a sampled check,
    not a proof of identical topology; a failed lookup may also need diagnosis.
    """
    ref_mesh, ref_gf = _find_pair(ref)
    agent_mesh, agent_gf = _find_pair(agent)
    sampling_time, notes = _time_guard(ref_gf, agent_gf)  # raises on transient time mismatch
    origin, size = _bbox(ref_mesh)
    n = probe or _DEFAULT_PROBE[len(size)]

    pts = sample_grid(size, n, origin=origin)
    t_ref = probe_field(ref_mesh, ref_gf, pts)
    t_agent = probe_field(agent_mesh, agent_gf, pts)

    missed = sum(a is None and b is not None for a, b in zip(t_agent, t_ref))
    extra = sum(a is not None and b is None for a, b in zip(t_agent, t_ref))
    if missed or extra:
        raise FieldCoverageMismatch(
            f"几何采样范围不一致: agent 缺失 {missed} 个参考实体点、多出 {extra} 个实体点 "
            "(例如漏挖空腔)。拒绝仅在共同区域计算温度误差；请检查几何或点定位失败。"
        )

    pairs = [(p, a, b) for p, a, b in zip(pts, t_agent, t_ref)
             if a is not None and b is not None]
    if not pairs:
        raise ValueError("没有任何探针点同时落在两个网格内 —— 两者几何不重叠")

    ref_vals = [b for _, _, b in pairs]
    diffs = [(abs(a - b), p) for p, a, b in pairs]
    worst, worst_at = max(diffs, key=lambda t: t[0])
    return Score(
        rms=(sum(d * d for d, _ in diffs) / len(diffs)) ** 0.5,
        max=worst,
        at=tuple(worst_at),
        span=max(ref_vals) - min(ref_vals),
        located=len(pairs),
        probed=len(pts),
        missed=missed,
        origin=origin,
        size=size,
        sampling_time=sampling_time,
        notes=notes,
    )


def compare(ref: Path, agent: Path, probe: int | None) -> int:
    print(f"参考解   : {_find_pair(ref)[1]}")
    print(f"agent    : {_find_pair(agent)[1]}")
    try:
        s = score(ref, agent, probe)
    except ValueError as e:
        print(f"\n✖ {e}")
        return 1

    print(f"采样域   : origin={[round(o, 6) for o in s.origin]} "
          f"size={[round(v, 6) for v in s.size]}")
    if s.sampling_time is not None:
        print(f"采样时刻 : t = {s.sampling_time} s  (两侧瞬态终时一致)")
    for note in s.notes:
        print(note)
    print(f"探针点   : {s.located}/{s.probed}"
          + (f"   ⚠ {s.missed} 点落在 agent 网格外" if s.missed else ""))
    print(f"参考量程 : {s.span:.6g}")
    if s.span <= 0:
        print("\n⚠ 参考解是常数场, 无法按量程归一化, 只给绝对值")
        print(f"RMS 误差 : {s.rms:.4e}\nMax 误差 : {s.max:.4e}")
        return 0

    print()
    print(f"RMS 误差 : {s.rms:.4e}   相对 {s.rel_rms:.4%}")
    print(f"Max 误差 : {s.max:.4e}   相对 {s.rel_max:.4%}   @ "
          + "(" + ", ".join(f"{c:.5g}" for c in s.at) + ")")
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
