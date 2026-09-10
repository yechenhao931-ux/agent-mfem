"""Run one benchmark case through the agent k times and report the success rate.

A single run tells you almost nothing. "Success rate" is a frequency, and the
claim this project actually makes — that constraining the LLM to fill a DSL and
rendering the C++ deterministically makes runs *reproducible* — can only show up
across repeats. So each run starts from the same NL and nothing else is carried
over, and the table below reports both what came out and how much it moved.

Two kinds of variation are separated on purpose, because they mean opposite
things:

  * **物理字段** (k, source, boundary values, geometry, problem type) differing
    between runs is a defect: the same sentence was understood two ways.
  * **数值字段** (mesh resolution, FE order, solver tolerance) differing is not.
    Those are free choices the NL deliberately leaves open, and the scoring
    threshold is set wide enough not to punish a reasonable one.

    python scripts/repeat_case.py case/case1 -k 5
    python scripts/repeat_case.py case/case1 -k 10 --tol 0.02 --keep

The case directory needs `prompt.txt` plus the frozen `ref.mesh` / `ref.gf`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.flow.pipeline import run_from_intent  # noqa: E402
from agent_mfem.llm import LLMClient  # noqa: E402
from agent_mfem.observability import RunLogger  # noqa: E402
from agent_mfem.runner import is_built, mfem_dir  # noqa: E402
from scripts.compare_fields import Score, score  # noqa: E402

# Fields the NL pins down. Any disagreement here means two runs read the same
# sentence differently — the failure this benchmark exists to count.
_PHYSICS_PREFIXES = ("problem.", "domain.dim", "domain.size", "domain.origin", "domain.voids",
                     "physics.", "numerics.time.t_end")
# Everything else is a discretization choice the NL leaves to the agent.

_PARSE_ROUNDS = re.compile(r"PARSE → DSL built \((\d+) 轮, (\d+) 处默认假设\)")


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Nested DSL dict -> {dot.path: scalar}, lists kept whole as one value."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    return {prefix.rstrip("."): obj}


def _split(flat: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    phys = {k: v for k, v in flat.items() if k.startswith(_PHYSICS_PREFIXES)}
    return phys, {k: v for k, v in flat.items() if k not in phys}


def _tool_calls(jsonl: Path) -> list[str] | None:
    """The ordered `name(arguments)` the model emitted, straight from the log."""
    if not jsonl.is_file():
        return None
    out: list[str] = []
    for line in jsonl.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") != "llm_response":
            continue
        for tc in (row.get("message") or {}).get("tool_calls") or []:
            fn = tc.get("function", {})
            out.append(f"{fn.get('name')}({fn.get('arguments')})")
    return out


async def _one(intent: str, workdir: Path, temperature: float | None,
               timeout: float) -> dict[str, Any]:
    """One independent NL → … → solution run. Never blocks on the console.

    Each run gets its own LLM client and log, so the tool calls below can be
    attributed to this run and nothing leaks between repeats.
    """
    asked: list[str] = []

    def ask_user(questions: list[str]) -> str:
        asked.extend(questions)
        return "没有更多信息了,请按常见工程默认值自行取值。"

    def ask_confirm(changes: list, rationale: str) -> bool:  # noqa: ARG001
        return True

    t0 = time.time()
    with RunLogger(path=workdir / "llm") as rl:
        kw = {} if temperature is None else {"temperature": temperature}
        llm = LLMClient(logger=rl, **kw)
        try:
            state = await run_from_intent(
                intent, llm, workdir,
                ask_user=ask_user, ask_confirm=ask_confirm,
                name="run", timeout=timeout, dump_solution=True,
            )
        except Exception as exc:  # Keep usage from completed calls even if a later call fails.
            return {
                "status": "error", "halt_reason": f"{type(exc).__name__}: {exc}",
                "attempts": 0, "parse_rounds": None, "asked": asked,
                "tool_calls": _tool_calls(workdir / "llm.jsonl"),
                "assumptions": [], "dsl": None, "seconds": time.time() - t0,
                **rl.usage_summary(),
            }
    elapsed = time.time() - t0

    rounds = next((int(m.group(1)) for t in state["trace"]
                   if (m := _PARSE_ROUNDS.search(t))), None)
    dsl = state.get("dsl")
    if dsl is not None:
        (workdir / "healed.json").write_text(
            json.dumps(dsl.normalized(), indent=2, ensure_ascii=False))
    return {
        "status": state["status"],
        "halt_reason": state.get("halt_reason"),
        "attempts": state.get("attempts", 0),
        "parse_rounds": rounds,
        "asked": asked,
        # What the LLM literally emitted, before defaults are applied. Comparing
        # this against the normalized DSL is the whole point: it separates "the
        # model said the same thing" from "the schema absorbed what it said".
        "tool_calls": _tool_calls(workdir / "llm.jsonl"),
        "assumptions": state.get("assumptions") or [],
        "dsl": dsl.normalized() if dsl is not None else None,
        "seconds": elapsed,
        **rl.usage_summary(),
    }


def _report(runs: list[dict[str, Any]], tol: float) -> None:
    # dt is the key discretization choice for a transient run, so surface it —
    # but only when the case actually is one, to keep steady tables narrow.
    transient = any((r.get("dsl") or {}).get("numerics", {}).get("time")
                    for r in runs)

    print(f"\n{'=' * (105 if transient else 96)}")
    dt_head = f"{'dt':>9}" if transient else ""
    print(f"  {'#':<3}{'状态':<7}{'解析轮':>7}{'修复':>5}{'追问':>5}{'阶':>4}"
          f"{'网格':>10}{dt_head}{'RMS(K)':>12}{'Max 相对':>11}{'判定':>7}{'耗时(s)':>9}")
    print(f"  {'-' * (101 if transient else 92)}")

    for i, r in enumerate(runs, 1):
        s: Score | None = r.get("score")
        d = r.get("dsl") or {}
        order = str(d.get("numerics", {}).get("fem", {}).get("order", "-"))
        res = d.get("domain", {}).get("mesh", {}).get("resolution")
        mesh = "×".join(map(str, res)) if res else "-"
        dt_col = ""
        if transient:
            tcfg = d.get("numerics", {}).get("time") or {}
            dt = tcfg.get("dt")
            dt_col = f"{dt:>9g}" if isinstance(dt, (int, float)) else f"{'-':>9}"
        if s is None:
            verdict, rms, rel = "FAIL", "-", "-"
        else:
            ok = r.get("status") == "done" and s.rel_max <= tol
            verdict = "PASS" if ok else "FAIL"
            rms, rel = f"{s.rms:.3e}", f"{s.rel_max:.4%}"
        print(f"  {i:<3}{r['status']:<7}{r['parse_rounds'] or '-':>7}{r['attempts']:>5}"
              f"{len(r['asked']):>5}{order:>4}{mesh:>10}{dt_col}{rms:>12}{rel:>11}"
              f"{verdict:>7}{r['seconds']:>9.1f}")

    ok = [r for r in runs if r.get("status") == "done" and r.get("score") and r["score"].rel_max <= tol]
    print(f"\n  成功率   : {len(ok)}/{len(runs)}   (判据: Max 误差 ≤ 参考量程的 {tol:.1%})")

    print("\n  ── Token 用量（API usage）──")
    for i, r in enumerate(runs, 1):
        total = r.get("total_tokens")
        if total is None:
            print(f"  第 {i} 次: N/A（未获得 usage）")
        else:
            coverage = ("完整" if r.get("usage_complete") else
                        f"不完整，{r.get('usage_missing_calls', '?')} 次请求缺少 usage")
            print(f"  第 {i} 次: {total} tokens（{coverage}）")

    for i, r in enumerate(runs, 1):
        if r["status"] != "done":
            print(f"  ⛔ 第 {i} 次 {r['status'].upper()}: {r['halt_reason']}")

    # ---- Where the variance goes -------------------------------------------
    # Three levels, and only the first two carry evidence. Reporting them apart
    # matters: the LLM emitting the same text is a weak claim, while the schema
    # collapsing *different* text onto one DSL is the mechanism being argued for.
    parsed = [r for r in runs if r.get("dsl")]
    if not parsed:
        return

    def _distinct(dicts: tuple[dict, ...]) -> tuple[int, dict[str, set]]:
        keys = set().union(*(d.keys() for d in dicts))
        varying = {k: {json.dumps(d.get(k), ensure_ascii=False) for d in dicts}
                   for k in sorted(keys)}
        return (len({json.dumps(d, sort_keys=True, ensure_ascii=False) for d in dicts}),
                {k: v for k, v in varying.items() if len(v) > 1})

    llm_out = [json.dumps(r["tool_calls"], ensure_ascii=False)
               for r in parsed if r.get("tool_calls") is not None]
    n_llm = len(set(llm_out))
    phys, nums = zip(*(_split(_flatten(r["dsl"])) for r in parsed))
    n_phys, phys_var = _distinct(phys)
    n_num, num_var = _distinct(nums)

    print(f"\n  ── 方差去了哪里 ({len(parsed)} 次) ──")
    if llm_out:
        print(f"  ① LLM 原始工具调用 : {n_llm} 种"
              + ("   (模型本身就没波动, 这轮测不出吸收效果)" if n_llm == 1
                 else f"   模型确实产生了 {n_llm} 种不同输出"))
    print(f"  ② 归一化后 DSL 物理 : {n_phys} 种"
          + ("   ✓ 同一句话每次理解一致" if n_phys == 1 else "   ✗ 被读出多种物理"))
    for k, vals in phys_var.items():
        print(f"        ⚠ {k} = {' | '.join(sorted(vals))}")
    if llm_out and n_llm > 1 and n_phys == 1:
        print(f"        ↑ {n_llm} 种 LLM 输出被 DSL 默认值/归一化吸收成 1 种")

    # Assumptions are fields the code filled in, not choices the model made, so
    # their stability is arithmetic rather than evidence. Say so rather than
    # letting a row of "1 种取值" read as a result.
    filled = sorted({a for r in parsed for a in r["assumptions"]})
    print(f"  ③ 数值字段         : {n_num} 种"
          + ("   ⚠ 主要由代码兜底填充, 非模型选择, 不作为证据" if filled else ""))
    for k, vals in num_var.items():
        print(f"        {k} = {' | '.join(sorted(vals))}")
    for a in filled:
        print(f"        · 代码填充: {a}")


async def main() -> int:
    p = argparse.ArgumentParser(description="同一用例重复跑 k 次, 统计成功率与复现性")
    p.add_argument("case", type=Path, help="用例目录 (含 prompt.txt + ref.mesh/ref.gf)")
    p.add_argument("-k", "--repeats", type=int, default=5, help="重复次数 (默认 5)")
    p.add_argument("--tol", type=float, default=0.02,
                   help="通过判据: Max 误差占参考量程的比例上限 (默认 0.02 = 2%%)")
    p.add_argument("--probe", type=int, default=None, help="每轴探针点数")
    p.add_argument("--timeout", type=float, default=1200, help="单次编译+运行超时(秒)")
    # Variance measured at near-greedy decoding says little: any pipeline looks
    # reproducible at T=0.1. Comparing against a free-coding agent running at its
    # own default requires matching this, and reporting what it was set to.
    p.add_argument("--temperature", type=float, default=None,
                   help="采样温度 (默认用 LLMClient 的 0.1)。与对照 agent 比方差时须调成一致")
    args = p.parse_args()

    prompt = args.case / "prompt.txt"
    if not prompt.is_file():
        raise SystemExit(f"找不到 {prompt}")
    if not (args.case / "ref.gf").is_file():
        raise SystemExit(f"{args.case} 缺少参考解 ref.gf —— 先跑 reference.cpp")
    if not is_built(mfem_dir()):
        raise SystemExit(f"MFEM 未编译: {mfem_dir()}")

    _load_env()
    intent = prompt.read_text().strip()
    # One directory per session, so a second k-run never overwrites the first's
    # artifacts and the runNN numbering stays unambiguous.
    out = ROOT / "workspace" / f"repeat_{args.case.name}" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    print(f"用例     : {args.case}")
    print(f"NL       : {intent[:60]}{'…' if len(intent) > 60 else ''}")
    print(f"重复     : {args.repeats} 次   通过判据 Max ≤ {args.tol:.1%} 量程")

    print(f"温度     : {args.temperature if args.temperature is not None else 'LLMClient 默认'}")

    runs: list[dict[str, Any]] = []
    for i in range(1, args.repeats + 1):
        workdir = out / f"run{i:02d}"
        workdir.mkdir(exist_ok=True)
        print(f"\n  ── 第 {i}/{args.repeats} 次 ──", flush=True)
        try:
            r = await _one(intent, workdir, args.temperature, args.timeout)
        except Exception as e:  # noqa: BLE001  一次崩溃不该带走整轮统计
            r = {"status": "error", "halt_reason": f"{type(e).__name__}: {e}",
                 "attempts": 0, "parse_rounds": None, "asked": [],
                 "tool_calls": None, "assumptions": [], "dsl": None, "seconds": 0.0}
        # Scoring is separate from running: a run can finish yet be unscorable
        # (nothing dumped, or a mesh that does not overlap the reference).
        try:
            r["score"] = score(args.case, workdir, args.probe)
        except (ValueError, SystemExit) as e:
            r["score"] = None
            r["score_error"] = str(e)
            print(f"    (无法打分: {e})")
        runs.append(r)
        print(f"    {r['status']}  "
              + (f"Max {r['score'].rel_max:.4%}" if r.get("score") else "无分数"))

    _report(runs, args.tol)
    (out / "summary.json").write_text(json.dumps(
        [{k: (v if k != "score" else (None if v is None else
              {"rms": v.rms, "max": v.max, "span": v.span, "rel_max": v.rel_max}))
          for k, v in r.items()} for r in runs], indent=2, ensure_ascii=False))
    print(f"\n  明细 → {(out / 'summary.json').relative_to(ROOT)}")
    print(f"  各次产物 → {out.relative_to(ROOT)}/runNN/")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
