"""标定一个用例的通过阈值 —— 数值误差地板 vs 物理错误天花板。

打分阈值不能拍脑袋。它要把两类误差分开:

  * **数值误差**:agent 自由选择的网格分辨率和有限元阶次带来的离散误差。这是**合理选择**,
    不该被判失败 —— 阈值必须高于它。
  * **物理错误**:漏掉一个热源、边界写反、块放错位置。这是**真失败** —— 阈值必须低于它。

本脚本把两者都实测出来:扫一份**已知物理正确**的 DSL 的 numerics 组合(地板),再跑
`<用例>/variants/*.json` 里手工构造的物理错误(天花板)。两者之间就是阈值的可选区间;
若二者重叠, 说明这个用例区分不了 agent, 该改用例设计而不是硬定一个数。

    python scripts/calibrate_threshold.py case/case2 case/case2/correct.json

用例目录需有 `ref.mesh` / `ref.gf`。变体是每个用例手写的 JSON,不做通用扰动 DSL ——
"哪个字段算物理错误"本来就是逐用例的判断。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL  # noqa: E402
from agent_mfem.runner import is_built, mfem_dir, probe_dsl  # noqa: E402
from scripts.compare_fields import score  # noqa: E402


def _solve(raw: dict, workdir: Path, tag: str, timeout: float) -> Path:
    d = copy.deepcopy(raw)
    d["output"]["name"] = tag
    rep = probe_dsl(HeatDSL.from_dict(d), workdir, name=tag,
                    timeout=timeout, dump_solution=True)
    if not rep.ok:
        raise RuntimeError(f"{tag} 求解失败 (phase={rep.phase}): "
                           + (rep.compile_log or rep.stderr)[:400])
    return workdir / f"{tag}.gf"


def main() -> int:
    p = argparse.ArgumentParser(description="标定用例阈值: 数值误差地板 vs 物理错误天花板")
    p.add_argument("case", type=Path, help="用例目录 (含 ref.mesh / ref.gf 和 variants/)")
    p.add_argument("correct", type=Path, help="已知物理正确的 DSL JSON")
    p.add_argument("--resolutions", type=int, nargs="+", default=[12, 16, 24, 32],
                   help="每轴单元数(各向同性), 默认 12 16 24 32")
    p.add_argument("--orders", type=int, nargs="+", default=[1, 2], help="有限元阶次")
    p.add_argument("--dts", type=float, nargs="+", default=None,
                   help="瞬态: 时间步 dt 扫描 (s)。默认用 DSL 自带的单点; 稳态忽略")
    p.add_argument("--probe", type=int, default=None, help="每轴探针点数")
    p.add_argument("--timeout", type=float, default=3600, help="单次编译+运行超时(秒)")
    args = p.parse_args()

    if not (args.case / "ref.gf").is_file():
        raise SystemExit(f"{args.case} 缺少参考解 ref.gf")
    if not is_built(mfem_dir()):
        raise SystemExit(f"MFEM 未编译: {mfem_dir()}")

    raw = json.loads(args.correct.read_text())
    dim = raw["domain"]["dim"]
    # dt is a real agent choice for transient runs (set_transient requires it), so
    # the numerical floor must sweep it too — else the O(dt) time error is invisible.
    transient = raw.get("problem", {}).get("type") == "transient_heat"
    if transient:
        base_dt = (raw.get("numerics", {}).get("time") or {}).get("dt")
        dts = args.dts or ([base_dt] if base_dt else None)
        if not dts:
            raise SystemExit("瞬态用例需 --dts 或 DSL 里带 numerics.time.dt")
    else:
        dts = [None]
    work = ROOT / "workspace" / f"calib_{args.case.name}"
    work.mkdir(parents=True, exist_ok=True)

    print(f"用例     : {args.case}")
    print(f"基准 DSL : {args.correct}  (物理已知正确" + (", 瞬态)" if transient else ")"))
    print(f"\n{'=' * 84}\n  数值误差地板 —— 同一份正确物理, 只改 agent 可自由选择的离散参数\n{'=' * 84}")
    head = f"  {'网格':<12}{'阶次':>5}" + (f"{'dt':>8}" if transient else "")
    print(head + f"{'自由度':>10}{'RMS 相对':>12}{'Max 相对':>12}{'耗时(s)':>10}")

    floor_rms = floor_max = 0.0
    for n in args.resolutions:
        for order in args.orders:
            for dt in dts:
                d = copy.deepcopy(raw)
                d["domain"]["mesh"]["resolution"] = [n] * dim
                d["numerics"]["fem"]["order"] = order
                tag = f"n{n}o{order}"
                if transient:
                    d["numerics"]["time"]["dt"] = dt
                    tag += f"dt{dt}"
                mesh_lbl = "×".join([str(n)] * dim)
                dt_lbl = f"{dt:>8g}" if transient else ""
                t0 = time.time()
                try:
                    gf = _solve(d, work, tag, args.timeout)
                    s = score(args.case, gf, args.probe)
                except (RuntimeError, ValueError) as e:
                    print(f"  {mesh_lbl:<12}{order:>5}{dt_lbl}   {str(e)[:44]}")
                    continue
                floor_rms = max(floor_rms, s.rel_rms)
                floor_max = max(floor_max, s.rel_max)
                print(f"  {mesh_lbl:<12}{order:>5}{dt_lbl}{s.located:>10}"
                      f"{s.rel_rms:>11.4%}{s.rel_max:>12.4%}{time.time()-t0:>10.1f}")

    vdir = args.case / "variants"
    variants = sorted(vdir.glob("*.json")) if vdir.is_dir() else []
    ceil_rms = ceil_max = float("inf")
    if variants:
        print(f"\n{'=' * 84}\n  物理错误天花板 —— 手工构造的真实错误, 用 agent 常见的 16^dim order 1 求解\n{'=' * 84}")
        print(f"  {'变体':<26}{'RMS 相对':>12}{'Max 相对':>12}{'耗时(s)':>10}")
        for v in variants:
            d = json.loads(v.read_text())
            d["domain"]["mesh"]["resolution"] = [16] * dim
            d["numerics"]["fem"]["order"] = 1
            t0 = time.time()
            try:
                gf = _solve(d, work, f"var_{v.stem}", args.timeout)
                s = score(args.case, gf, args.probe)
            except (RuntimeError, ValueError) as e:
                print(f"  {v.stem:<26} {str(e)[:48]}")
                continue
            ceil_rms = min(ceil_rms, s.rel_rms)
            ceil_max = min(ceil_max, s.rel_max)
            print(f"  {v.stem:<26}{s.rel_rms:>11.4%}{s.rel_max:>12.4%}{time.time()-t0:>10.1f}")

    print(f"\n{'=' * 78}\n  结论\n{'=' * 78}")
    print(f"  数值误差地板 (最差的合理离散选择) : RMS {floor_rms:.4%}   Max {floor_max:.4%}")
    if variants:
        print(f"  物理错误天花板 (最轻微的真错误)   : RMS {ceil_rms:.4%}   Max {ceil_max:.4%}")
        for name, lo, hi in (("RMS", floor_rms, ceil_rms), ("Max", floor_max, ceil_max)):
            if hi <= lo:
                print(f"  ✗ {name}: 地板 {lo:.4%} ≥ 天花板 {hi:.4%} —— **区间为空**, "
                      "该指标区分不了正确与错误, 需改用例设计")
            else:
                print(f"  ✓ {name}: 可选区间 ({lo:.4%}, {hi:.4%}), 相差 {hi/lo:.1f}×; "
                      f"建议取 {lo * (hi / lo) ** 0.5:.2%} (几何中点)")
    print(f"\n  中间产物 → {work.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
