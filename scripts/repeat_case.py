"""Repeat a benchmark; report flow completion, reference error and ZZ separately.

A single run tells you almost nothing. "Success rate" is a frequency, and the
claim this project actually makes — that constraining the LLM to fill a DSL and
rendering the C++ deterministically makes runs *reproducible* — can only show up
across repeats. So each run starts from the same NL and nothing else is carried
over, and the table below reports both what came out and how much it moved.

Two kinds of variation are separated on purpose, because they mean opposite
things:

  * **物理字段** (k, source, boundary values, geometry, problem type) differing
    between runs is a defect: the same sentence was understood two ways.
  * **数值字段** (mesh resolution, FE order, solver tolerance) may vary only
    when the requirement leaves them open; agreement alone does not prove compliance.

    python scripts/repeat_case.py case/case1 -k 5
    python scripts/repeat_case.py case/case1 -k 10 --tol 0.02 --accuracy-mode adaptive
    python scripts/repeat_case.py --report-only workspace/repeat_case100/RUN --tol 0.0834

The case directory needs `prompt.txt` plus the frozen `ref.mesh` / `ref.gf`.
New runs archive the input `prompt.txt`. Each successful NL parse writes
`runNN/parsed_dsl.json` before checking or solving; `healed.json` is the final DSL.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, redirect_stdout
import copy
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.flow.pipeline import run_from_intent, run_repair_loop  # noqa: E402
from agent_mfem.dsl import HeatDSL  # noqa: E402
from agent_mfem.accuracy import AccuracyPolicy, constrain_policy, locked_paths  # noqa: E402
from agent_mfem.llm import LLMClient  # noqa: E402
from agent_mfem.observability import RunLogger  # noqa: E402
from agent_mfem.runner import is_built, mfem_dir  # noqa: E402
from agent_mfem.result_review import ReviewPolicy, constrain_review_policy  # noqa: E402
from agent_mfem.process_control import bounded_process  # noqa: E402
from scripts.compare_fields import Score, score, _read_meta  # noqa: E402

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


def _canonical_dsl(dsl: dict) -> dict:
    """Ignore unreferenced void labels for comparison only; never rewrite a DSL.

    Coordinates/other properties remain significant. Referenced labels are kept
    conservatively so a future per-cavity boundary condition cannot be hidden.
    """
    result = copy.deepcopy(dsl)
    voids = result.get("domain", {}).get("voids", [])
    if not voids or not all(isinstance(v, dict) and isinstance(v.get("name"), str) for v in voids):
        return result
    rest = copy.deepcopy(result)
    rest["domain"].pop("voids", None)
    labels = [v["name"] for v in voids]
    # Include any non-name void property, too, in the reference search.
    serialized = json.dumps([rest, [{k: v for k, v in item.items() if k != "name"}
                                   for item in voids]], ensure_ascii=False)
    if any(label in serialized for label in labels):
        return result
    for item in voids:
        item.pop("name")
    voids.sort(key=lambda v: json.dumps(v, sort_keys=True))
    return result


def _score_dict(value) -> dict | None:
    if value is None:
        return None
    data = {**asdict(value), "rel_max": value.rel_max} if isinstance(value, Score) else dict(value)
    # Zero reference range/NaN is unassessable, not PASS and not JSON NaN.
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in data.items()}


def _score_run(case: Path, workdir: Path, run: dict, probe: int | None = None):
    if (run.get('status') in ('timeout', 'interrupted', 'error') or run.get('timed_out')
            or str(run.get('halt_reason', '')).startswith(('worker_', 'run_cleanup_'))):
        raise ValueError('本轮已超时或中断，不使用残留温度场评分')
    if run.get("halt_reason") == "result_review_unsupported_transient":
        raise ValueError("--review-allow-mesh 当前仅支持稳态；瞬态任务在求解前停止，未生成温度场。"
                         "请移除此参数（瞬态可单独使用 --llm-result-review 审阅最坏步真实残差）；不是缺少 --dump-solution")
    if run.get("halt_reason") == "accuracy_dof_budget_exhausted":
        ndofs = (run.get("solver_diag") or {}).get("ndofs", "未知")
        raise ValueError(f"求解前自由度预算超限（ndofs={ndofs}），未生成本轮温度场；不是缺少 --dump-solution")
    return score(case, workdir, probe)


def _reference_status(run: dict, tol: float) -> str:
    # A valid last solve may stop at the later accuracy gate. Runtime failures
    # must not pass by accidentally scoring a stale GF left in the directory.
    accuracy_halt = (run.get("status") == "halt"
                     and str(run.get("halt_reason", "")).startswith("accuracy_")
                     and run.get("solver_phase") == "done"
                     and (run.get("accuracy") or {}).get("status") in
                         ("satisfied", "needs_refinement", "unavailable"))
    if (run.get("status") != "done" and not accuracy_halt
            or run.get("solver_ok") is False or run.get("phys_check_ok") is False):
        return "ERROR" if run.get("status") == "error" else "N/A"
    data = _score_dict(run.get("score"))
    value = (data or {}).get("rel_max")
    metrics = [(data or {}).get(k) for k in ("rms", "max", "span")]
    if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in metrics)
            or metrics[-1] == 0):
        return "ERROR" if run.get("score_error") else "N/A"
    return "PASS" if value <= tol else "FAIL"


def _serializable_runs(runs: list[dict], tol: float) -> list[dict]:
    return [{**r, "score": _score_dict(r.get("score")),
             "reference_status": _reference_status(r, tol)} for r in runs]


def _save_report(out: Path, runs: list[dict], tol: float, *, source: dict | None = None) -> None:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        _report(runs, tol)
    (out / "report.txt").write_text(buffer.getvalue(), encoding="utf-8")
    data = {"reference_tolerance": tol, "source": source,
            "counts": {"runs": len(runs), "flow_done": sum(r.get("status") == "done" for r in runs),
                       "reference_pass": sum(_reference_status(r, tol) == "PASS" for r in runs),
                       "zz_satisfied": sum((r.get("accuracy") or {}).get("status") == "satisfied" for r in runs)},
            "runs": _serializable_runs(runs, tol)}
    enabled = [r for r in runs if r.get("result_review_enabled")]
    if enabled:
        data["counts"].update(result_review_enabled=len(enabled),
                              result_review_accepted=sum(r.get("result_review_status") == "accepted" for r in enabled))
    (out / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(buffer.getvalue(), end="")


def _replay(directory: Path, tol: float) -> Path:
    """Reclassify saved scores, never rerun models/solvers or rewrite source logs."""
    summary = directory / "summary.json"
    raw = summary.read_bytes()
    runs = json.loads(raw)
    if not isinstance(runs, list) or not runs or not all(isinstance(r, dict) for r in runs):
        raise ValueError("summary.json 必须是非空的逐轮记录数组")
    sources = {str(summary.resolve()): hashlib.sha256(raw).hexdigest()}
    for i, run in enumerate(runs, 1):
        path = directory / f"run{i:02d}" / "accuracy_report.json"
        if path.is_file():
            contents = path.read_bytes()
            saved = json.loads(contents)
            sources[str(path.resolve())] = hashlib.sha256(contents).hexdigest()
            # Historical mode absence means the legacy adaptive behavior.
            run.setdefault("accuracy", saved.get("result"))
            run.setdefault("accuracy_mode", saved.get("policy", {}).get("mode", "adaptive"))
            run.setdefault("accuracy_attempts", saved.get("attempts", 0))
            run.setdefault("accuracy_warning", saved.get("warning"))
            run.setdefault("solver_phase", saved.get("latest_run_phase"))
    out = directory / "reports" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    out.mkdir(parents=True)
    print("离线重报：沿用已有分数、原始模式与流程状态；不调用模型、不求解、不改写旧 summary。")
    _save_report(out, runs, tol, source={"kind": "offline_reclassification", "files_sha256": sources})
    print(f"\n新报告 → {out.resolve()}")
    return out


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
               timeout: float, accuracy_policy: AccuracyPolicy | None = None,
               result_review_policy: ReviewPolicy | None = None, *,
               initial_dsl: HeatDSL | None = None, repair_policy: str = "full",
               max_attempts: int = 8, max_sanity_attempts: int = 5,
               enable_sanity: bool = True, include_state_snapshot: bool = True) -> dict[str, Any]:
    """One independent NL → … → solution run. Never blocks on the console.

    Each run gets its own LLM client and log, so the tool calls below can be
    attributed to this run and nothing leaks between repeats.
    """
    asked: list[str] = []
    policy = accuracy_policy or AccuracyPolicy(mode="report")
    if initial_dsl is not None:
        policy = constrain_policy(policy, intent)
        result_review_policy = constrain_review_policy(result_review_policy, intent, policy)

    def ask_user(questions: list[str]) -> str:
        asked.extend(questions)
        return "没有更多信息了,请按常见工程默认值自行取值。"

    def ask_confirm(changes: list, rationale: str) -> bool:  # noqa: ARG001
        return True

    t0 = time.time()
    with ExitStack() as stack:
        rl = stack.enter_context(RunLogger(path=workdir / "llm"))
        kw = {} if temperature is None else {"temperature": temperature}
        llm = LLMClient(logger=rl, **kw)
        review_rl = (stack.enter_context(RunLogger(path=workdir / "result_review_llm"))
                     if result_review_policy is not None else None)
        review_llm = LLMClient(logger=review_rl, **kw) if review_rl is not None else None
        try:
            common = dict(ask_confirm=ask_confirm, name="run", timeout=timeout, dump_solution=True,
                accuracy_policy=policy,
                result_review_policy=result_review_policy, result_review_llm=review_llm,
                repair_policy=repair_policy, max_attempts=max_attempts,
                max_sanity_attempts=max_sanity_attempts, enable_sanity=enable_sanity)
            if initial_dsl is None:
                state = await run_from_intent(intent, llm, workdir, ask_user=ask_user,
                    include_state_snapshot=include_state_snapshot, save_parsed_dsl=True, **common)
            else:
                # Each repetition starts with an independent copy of the same DSL.
                state = await run_repair_loop(initial_dsl.model_copy(deep=True), llm, workdir, **common)
        except Exception as exc:  # Keep usage from completed calls even if a later call fails.
            return {
                "status": "error", "halt_reason": f"{type(exc).__name__}: {exc}",
                "attempts": 0, "parse_rounds": None, "asked": asked,
                "tool_calls": _tool_calls(workdir / "llm.jsonl"),
                "assumptions": [], "dsl": None, "seconds": time.time() - t0,
                "accuracy_mode": policy.mode, "accuracy": None,
                "accuracy_strategy": policy.strategy or "llm",
                "result_review_enabled": result_review_policy is not None,
                "result_review_status": "error" if result_review_policy is not None else "disabled",
                "result_review_calls": review_rl.turns if review_rl else 0,
                "result_review_usage": review_rl.usage_summary() if review_rl else None,
                **_combined_usage(rl, review_rl),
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
        "accuracy_mode": policy.mode,
        "accuracy_strategy": policy.strategy or "llm",
        "accuracy": state["accuracy"].as_dict() if state.get("accuracy") else None,
        "accuracy_attempts": state.get("accuracy_attempts", 0),
        "temporal_history": state.get("temporal_history", []),
        "locked_parameter_paths": locked_paths(state.get("accuracy_policy", policy)),
        "accuracy_actions": [item["proposal"]["changes"] for item in state.get("accuracy_history", [])
                             if item.get("proposal", {}).get("accepted")],
        "accuracy_warning": state.get("accuracy_warning"),
        "mesh_budget_history": state.get("mesh_budget_history", []),
        "numerical_history": state.get("numerical_history", []),
        "numerical_run_seconds": sum(item["seconds"] for item in state.get("numerical_history", [])),
        "numerical_run_count": len(state.get("numerical_history", [])),
        "solver_diag": state["report"].diag if state.get("report") else None,
        "solver_phase": state["report"].phase if state.get("report") else None,
        "solver_ok": state["report"].ok if state.get("report") else None,
        "phys_check_ok": state["phys"].ok if state.get("phys") else None,
        "result_review_enabled": result_review_policy is not None,
        "result_review_status": state.get("result_review_status", "not_run" if result_review_policy else "disabled"),
        "result_review_calls": review_rl.turns if review_rl else 0,
        "result_review_repairs": state.get("result_review_repairs", 0),
        "result_review_spatial_checks": state.get("result_review_spatial_checks", 0),
        "result_review_stop_reason": state.get("result_review_stop_reason"),
        "result_review_usage": review_rl.usage_summary() if review_rl else None,
        "result_review_tool_calls": _tool_calls(workdir / "result_review_llm.jsonl") if review_rl else None,
        "result_review_history": state.get("result_review_history", []),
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
        **_combined_usage(rl, review_rl),
    }


def _combined_usage(*loggers) -> dict:
    """Sum API-reported subtotals, retaining missing-usage coverage on failures."""
    usages = [logger.usage_summary() for logger in loggers if logger is not None]
    reported = sum(u["usage_reported_calls"] for u in usages)
    missing = sum(u["usage_missing_calls"] for u in usages)
    available = reported > 0 or missing == 0
    return {
        **{key: sum(u[key] or 0 for u in usages) if available else None
           for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "token_source": "api_usage" if available else "unavailable",
        "usage_reported_calls": reported, "usage_missing_calls": missing,
        "usage_complete": missing == 0,
    }


def _partial_usage(workdir):
    """Recover flushed API usage after killing a worker, without modifying its logs."""
    requests = reported = total = 0
    prompt = completion = 0
    found = damaged = False
    for name in ('llm.jsonl', 'result_review_llm.jsonl'):
        path = workdir / name
        if not path.is_file():
            continue
        found = True
        for line in path.read_text(errors='replace').splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                damaged = True
                continue
            if not isinstance(event, dict):
                damaged = True
                continue
            requests += event.get('event') == 'llm_request'
            usage = event.get('usage') if isinstance(event.get('usage'), dict) else {}
            if event.get('event') != 'llm_response' or not (
                    type(usage.get('total_tokens')) is int and usage['total_tokens'] >= 0):
                continue
            reported += 1
            total += usage['total_tokens']
            for key in ('prompt_tokens', 'completion_tokens'):
                value = usage.get(key)
                valid = type(value) is int and value >= 0
                if key == 'prompt_tokens':
                    prompt = prompt + value if prompt is not None and valid else None
                else:
                    completion = completion + value if completion is not None and valid else None
    damaged = damaged or reported > requests
    missing = max(0, requests - reported)
    available = reported > 0 or found and requests == 0 and not damaged
    return {'total_tokens': total if available else None,
            'prompt_tokens': prompt if available else None,
            'completion_tokens': completion if available else None,
            'token_source': 'api_usage' if available else 'unavailable',
            'usage_reported_calls': reported, 'usage_missing_calls': missing,
            'usage_complete': found and missing == 0 and not damaged}


def _one_bounded(intent, workdir, temperature, timeout, *, run_timeout, **options):
    """Use a process boundary: synchronous meshing/compilation cannot block the deadline."""
    config = dict(intent=intent, workdir=str(workdir), temperature=temperature, timeout=timeout, **options)
    for name in ('accuracy_policy', 'result_review_policy', 'initial_dsl'):
        if config.get(name) is not None:
            config[name] = config[name].model_dump(mode='json')
    source = workdir / 'worker_input.json'
    source.write_text(json.dumps(config, ensure_ascii=False, allow_nan=False) + '\n')
    interrupted = False
    try:
        execution = bounded_process(
            [sys.executable, str(ROOT / 'scripts/repeat_case_worker.py'), str(source)], ROOT,
            workdir / 'stdout.log', workdir / 'stderr.log', run_timeout,
            execution_path=workdir / 'execution.json',
            progress=lambda seconds: print(f'    本轮仍在运行 {seconds:.0f}s / {run_timeout:g}s', flush=True))
    except KeyboardInterrupt:
        interrupted = True
        execution = json.loads((workdir / 'execution.json').read_text())
    except RuntimeError:
        execution = json.loads((workdir / 'execution.json').read_text())
        if execution.get('cleanup_complete') is not False:
            raise
    result_path = workdir / 'worker_result.json'
    result = None
    if execution['cleanup_complete'] and not execution['timed_out'] and not interrupted and execution['returncode'] == 0:
        try:
            result = json.loads(result_path.read_text())
            if not isinstance(result, dict):
                result = None
        except (OSError, ValueError):
            pass
    if result is None:
        status = 'interrupted' if interrupted else 'timeout' if execution['timed_out'] else 'error'
        result = {'status': status, 'halt_reason': 'run_cleanup_failed' if not execution['cleanup_complete'] else
                  'run_interrupted' if interrupted else
                  'run_wall_timeout' if execution['timed_out'] else 'worker_failed_or_invalid_result',
                  'attempts': 0, 'parse_rounds': None, 'asked': [], 'tool_calls': None,
                  'assumptions': [], 'dsl': None, 'accuracy': None,
                  'accuracy_mode': options['accuracy_policy'].mode,
                  'accuracy_strategy': options['accuracy_policy'].strategy or 'llm',
                  'solver_ok': False, 'solver_phase': status, 'phys_check_ok': False,
                  **_partial_usage(workdir)}
    else:
        result['worker_seconds'] = result.get('seconds')
    result.update(seconds=execution['elapsed_seconds'], timed_out=execution['timed_out'],
                  run_wall_timeout_s=run_timeout, execution=execution)
    return result


def _report(runs: list[dict[str, Any]], tol: float) -> None:
    # dt is the key discretization choice for a transient run, so surface it —
    # but only when the case actually is one, to keep steady tables narrow.
    transient = any((r.get("dsl") or {}).get("numerics", {}).get("time")
                    for r in runs)

    print(f"\n{'=' * 140}")
    dt_head = f"{'dt':>9}" if transient else ""
    print(f"  {'#':<3}{'流程':<7}{'解析轮':>7}{'修复':>5}{'追问':>5}{'阶':>4}"
          f"{'网格':>10}{dt_head}{'RMS(K)':>12}{'Max 相对':>11}{'参考判定':>9}"
          f"{'ZZ 状态':>18}{'ZZ 相对':>11}{'模式':>10}{'耗时(s)':>9}")
    print(f"  {'-' * 136}")

    for i, r in enumerate(runs, 1):
        s = _score_dict(r.get("score"))
        d = r.get("dsl") or {}
        order = str(d.get("numerics", {}).get("fem", {}).get("order", "-"))
        res = d.get("domain", {}).get("mesh", {}).get("resolution")
        mesh = "×".join(map(str, res)) if res else "-"
        dt_col = ""
        if transient:
            tcfg = d.get("numerics", {}).get("time") or {}
            dt = tcfg.get("dt")
            dt_col = f"{dt:>9g}" if isinstance(dt, (int, float)) else f"{'-':>9}"
        verdict = _reference_status(r, tol)
        rms = f"{s['rms']:.3e}" if s and s.get("rms") is not None else "-"
        rel = f"{s['rel_max']:.4%}" if s and s.get("rel_max") is not None else "-"
        accuracy = r.get("accuracy") or {}
        zz_status = accuracy.get("status", "N/A")
        zz = accuracy.get("relative_indicator")
        zz_text = f"{zz:.4%}" if isinstance(zz, (int, float)) and math.isfinite(zz) else "-"
        print(f"  {i:<3}{r.get('status', 'unknown'):<7}{r.get('parse_rounds') or '-':>7}{r.get('attempts', 0):>5}"
              f"{len(r.get('asked', [])):>5}{order:>4}{mesh:>10}{dt_col}{rms:>12}{rel:>11}"
              f"{verdict:>9}{zz_status:>18}{zz_text:>11}{r.get('accuracy_mode', 'unknown'):>10}{r.get('seconds', 0):>9.1f}")

    reference_pass = sum(_reference_status(r, tol) == "PASS" for r in runs)
    done = sum(r.get("status") == "done" for r in runs)
    zz_pass = sum((r.get("accuracy") or {}).get("status") == "satisfied" for r in runs)
    zz_assessed = sum((r.get("accuracy") or {}).get("status") in ("satisfied", "needs_refinement") for r in runs)
    ref_unknown = sum(_reference_status(r, tol) in ("ERROR", "N/A") for r in runs)
    print(f"\n  参考误差阈值通过 : {reference_pass}/{len(runs)}  (Max ≤ 参考量程的 {tol:.2%}；无有效评分 {ref_unknown})")
    print(f"  ZZ 空间指标达标 : {zz_pass}/{len(runs)}  (有效判断 {zz_assessed}/{len(runs)}；不是温度误差)")
    print(f"  流程正常完成   : {done}/{len(runs)}  (原始 status=done；不改写历史 HALT)")
    print("  三项独立报告；参考误差达标不代表完整物理验收，ZZ N/A/disabled 不算达标。")

    reviewed = [r for r in runs if r.get("result_review_enabled")]
    if reviewed:
        print("\n  ── LLM 结果审阅（独立于参考误差与 ZZ）──")
        for i, r in enumerate(runs, 1):
            if not r.get("result_review_enabled"):
                continue
            tokens = (r.get("result_review_usage") or {}).get("total_tokens")
            print(f"  第 {i} 次: {r.get('result_review_status', 'not_run')}，"
                  f"审阅请求 {r.get('result_review_calls', 0)} 次，修复 {r.get('result_review_repairs', 0)} 次，"
                  f"空间验证 {r.get('result_review_spatial_checks', 0)} 次，"
                  f"审阅 tokens={tokens if tokens is not None else 'N/A'}")
            if r.get("result_review_stop_reason"):
                print(f"    停止原因: {r['result_review_stop_reason']}")
        passed = sum(r.get("result_review_status") == "accepted" for r in reviewed)
        print(f"  代数结果审阅通过 : {passed}/{len(reviewed)}；下方总 token 已包含审阅用量。")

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
        if r.get("status") != "done":
            print(f"  ⛔ 第 {i} 次 {r.get('status', 'unknown').upper()}: {r.get('halt_reason')}")
        if r.get("accuracy_warning"):
            print(f"  ⚠ 第 {i} 次 ZZ: {r['accuracy_warning']}")
        if r.get("score_error"):
            print(f"  ⚠ 第 {i} 次参考评分: {r['score_error']}")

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
    phys, nums = zip(*(_split(_flatten(_canonical_dsl(r["dsl"]))) for r in parsed))
    n_phys, phys_var = _distinct(phys)
    n_num, num_var = _distinct(nums)

    print(f"\n  ── 方差去了哪里 ({len(parsed)} 次) ──")
    if llm_out:
        print(f"  ① LLM 原始工具调用 : {n_llm} 种"
              + ("   (模型本身就没波动, 这轮测不出吸收效果)" if n_llm == 1
                 else f"   模型确实产生了 {n_llm} 种不同输出"))
    print(f"  ② 物理字段签名     : {n_phys} 种（忽略未被引用的孔名称与排列，不改动原 DSL）"
          + ("   ✓ 字段一致，不等于已证明需求理解正确" if n_phys == 1 else "   ⚠ 存在字段差异，需核验"))
    for k, vals in phys_var.items():
        print(f"        ⚠ {k} = {' | '.join(sorted(vals))}")
    if llm_out and n_llm > 1 and n_phys == 1:
        print(f"        ↑ {n_llm} 种 LLM 输出对应 1 种比较签名（含命名规范化，不能全归因于 DSL）")

    # Assumptions are fields the code filled in, not choices the model made, so
    # their stability is arithmetic rather than evidence. Say so rather than
    # letting a row of "1 种取值" read as a result.
    filled = sorted({a for r in parsed for a in r.get("assumptions", [])})
    print(f"  ③ 数值字段         : {n_num} 种"
          + ("   ⚠ 主要由代码兜底填充, 非模型选择, 不作为证据" if filled else ""))
    for k, vals in num_var.items():
        print(f"        {k} = {' | '.join(sorted(vals))}")
    for a in filled:
        print(f"        · 代码填充: {a}")


async def main() -> int:
    p = argparse.ArgumentParser(description="重复仿真，分别报告流程、参考误差、ZZ 与复现性")
    p.add_argument("case", type=Path, nargs="?", help="用例目录 (含 prompt.txt + ref.mesh/ref.gf)")
    p.add_argument("--report-only", type=Path, help="从已有实验目录离线生成新报告；不调用模型/求解器")
    p.add_argument("-k", "--repeats", type=int, default=5, help="重复次数 (默认 5)")
    p.add_argument("--tol", type=float, default=None,
                   help="参考误差阈值（新运行默认 0.02）；旧数据重报须指定或有实验配置")
    p.add_argument("--accuracy-mode", choices=("report", "adaptive"), default="report",
                   help="ZZ report 仅诊断（默认）；adaptive 允许受约束的精度改进")
    p.add_argument("--accuracy-strategy", choices=("llm", "p_first", "h_first"),
                   help="独立精度策略；固定策略每轮优先升阶/加密，不可用时换另一动作。省略保持旧行为")
    p.add_argument("--no-accuracy-check", action="store_true", help="关闭 ZZ（消融），不记作 ZZ 达标")
    p.add_argument("--accuracy-target", type=float, default=.02, help="ZZ 目标，与 --tol 独立")
    p.add_argument("--max-accuracy-attempts", type=int, default=4, help="精度改进预算，与普通修复次数独立")
    p.add_argument("--accuracy-max-order", type=int, default=4)
    p.add_argument("--accuracy-max-dofs", type=int, default=200000)
    p.add_argument("--temporal-target-k", type=float, help="瞬态时间步减半检查容差（K），默认关闭")
    p.add_argument("--temporal-adapt", action=argparse.BooleanOptionalAction, default=None,
                   help="开启时间检查后，默认允许调整未指定或标为初始值的步长；--no-temporal-adapt 仅诊断")
    p.add_argument("--initial-parameter", action="append", choices=("mesh", "order", "dt", "solver_tol", "max_iter"),
                   default=[], help="将给出的数值标记为可调整初值，可重复；明确固定或禁止修改时优先锁定")
    p.add_argument("--accuracy-lock-dt", action="store_true", help="锁住正式解的时间步长，适用于所有修复阶段")
    p.add_argument("--temporal-strategy", choices=("halve", "llm"),
                   help="超差且允许改步长时，由规则或 LLM 提议采用已复算的半步解")
    p.add_argument("--temporal-max-pairs", type=int, default=5, help="半步复算总次数上限（1 至 5）")
    p.add_argument("--accuracy-lock-order", action="store_true")
    p.add_argument("--accuracy-lock-mesh", action="store_true")
    p.add_argument("--llm-result-review", action="store_true",
                   help="每次求解后调用 LLM 审阅真实残差（稳态单步/瞬态最坏步），允许受约束的求解器修复")
    p.add_argument("--review-max-repairs", type=int, default=4, help="每次测评的结果审阅修复预算（默认 4）")
    p.add_argument("--review-max-calls", type=int, default=12, help="每次测评的审阅调用预算，含重复/无效提案（默认 12）")
    p.add_argument("--review-timeout", type=float, default=60, help="单次模型审阅超时秒数（默认 60）")
    p.add_argument("--review-allow-mesh", action="store_true", help="允许内置quad/hex网格数量调整，并强制双网格场验证")
    p.add_argument("--review-max-iterations", type=int, default=10000, help="审阅候选及验证求解的迭代上限")
    p.add_argument("--review-max-dofs", type=int, default=200000, help="候选及加密验证网格的自由度上限")
    p.add_argument("--review-max-spatial-checks", type=int, default=3, help="额外空间验证求解次数上限")
    p.add_argument("--review-spatial-delta", type=float, default=.1, help="双网格采样最大温差限值，单位K（默认0.1）")
    p.add_argument("--review-residual-tol", type=float, default=1e-8,
                   help="独立真实相对残差验收阈值；与参考误差 --tol 无关")
    p.add_argument("--probe", type=int, default=None, help="每轴探针点数")
    p.add_argument("--timeout", type=float, default=1200,
                   help="单次求解进程限时；编译和网格生成也受 --run-timeout 总限时约束（秒）")
    p.add_argument('--run-timeout', type=float, default=900,
                   help='每轮完整流程墙钟上限，含解析/LLM/网格/编译/全部重算（秒，默认900）')
    p.add_argument("--output-dir", type=Path, help="指定本次实验新目录；已存在时拒绝覆盖")
    p.add_argument("--initial-dsl", type=Path, help="固定初始DSL，跳过NL解析，用于隔离修复能力")
    p.add_argument("--repair-policy", choices=("full", "deterministic_only", "llm_only"), default="full")
    p.add_argument("--max-attempts", type=int, default=8, help="运行失败修复预算；0关闭该分支")
    p.add_argument("--max-sanity-attempts", type=int, default=5, help="前置检查修复预算；0保留检查但不修复")
    p.add_argument("--no-sanity", action="store_true", help="绕过前置检查，限固定DSL隔离实验")
    p.add_argument("--no-state-snapshot", action="store_true", help="NL解析不发送已填写快照（消融）")
    # Variance measured at near-greedy decoding says little: any pipeline looks
    # reproducible at T=0.1. Comparing against a free-coding agent running at its
    # own default requires matching this, and reporting what it was set to.
    p.add_argument("--temperature", type=float, default=None,
                   help="采样温度 (默认用 LLMClient 的 0.1)。与对照 agent 比方差时须调成一致")
    args = p.parse_args()
    if (args.temporal_adapt or args.temporal_strategy == "llm") and args.temporal_target_k is None:
        p.error("时间步自适应或 LLM 时间步策略需要 --temporal-target-k")

    if args.tol is not None and (not math.isfinite(args.tol) or args.tol <= 0):
        p.error("--tol 必须为有限正数")
    if args.report_only:
        if args.llm_result_review:
            p.error("--report-only 只重报已有结果，不能启用新的 LLM 审阅")
        if args.case:
            p.error("--report-only 不接受用例目录位置参数")
        try:
            if args.tol is None:
                metadata = args.report_only / "experiment.json"
                if not metadata.is_file():
                    p.error("旧实验未保存阈值，请显式指定 --tol（不会猜测原实验阈值）")
                args.tol = json.loads(metadata.read_text())["reference_tolerance"]
            if type(args.tol) not in (int, float) or not math.isfinite(args.tol) or args.tol <= 0:
                p.error("实验中的参考阈值无效，请显式指定 --tol")
            _replay(args.report_only, args.tol)
        except (OSError, ValueError, KeyError, TypeError) as error:
            p.error(f"无法离线重报: {error}")
        return 0
    if not args.case:
        p.error("必须提供用例目录，或使用 --report-only")
    if args.repeats < 1 or any(not math.isfinite(v) or v <= 0 for v in (args.timeout, args.run_timeout)):
        p.error("重复次数和超时必须为正数")
    if args.max_attempts < 0 or args.max_sanity_attempts < 0:
        p.error("修复预算不得为负数")
    if args.probe is not None and args.probe < 2:
        p.error("--probe 至少为2")
    if args.temperature is not None and not math.isfinite(args.temperature):
        p.error("temperature必须为有限值")
    if args.no_sanity and args.initial_dsl is None:
        p.error("--no-sanity 仅用于 --initial-dsl 隔离实验")
    try:
        initial_dsl = HeatDSL.model_validate_json(args.initial_dsl.read_text()) if args.initial_dsl else None
    except (OSError, ValueError) as error:
        p.error(f"初始DSL无效: {error}")
    args.tol = .02 if args.tol is None else args.tol
    if args.review_allow_mesh and not args.llm_result_review:
        p.error("--review-allow-mesh 需要 --llm-result-review")
    try:
        policy = AccuracyPolicy(mode=args.accuracy_mode, enabled=not args.no_accuracy_check,
                                strategy=args.accuracy_strategy, relative_target=args.accuracy_target,
                                max_attempts=args.max_accuracy_attempts, max_order=args.accuracy_max_order,
                                max_dofs=args.accuracy_max_dofs,
                                initial_parameters=tuple(args.initial_parameter), temporal_target_k=args.temporal_target_k,
                                temporal_strategy=args.temporal_strategy or ("llm" if args.accuracy_strategy == "llm" else "halve"),
                                temporal_adapt=args.temporal_target_k is not None and args.temporal_adapt is not False and not args.accuracy_lock_dt,
                                allow_time_step_change=not args.accuracy_lock_dt,
                                temporal_max_pairs=args.temporal_max_pairs,
                                allow_order_increase=not args.accuracy_lock_order,
                                allow_mesh_refinement=not args.accuracy_lock_mesh)
        review_policy = (ReviewPolicy(relative_residual=args.review_residual_tol,
                                      max_repairs=args.review_max_repairs,
                                      max_review_calls=args.review_max_calls,
                                      review_timeout=args.review_timeout,
                                      allow_mesh_changes=args.review_allow_mesh,
                                      max_iterations=args.review_max_iterations,
                                      max_dofs=args.review_max_dofs,
                                      max_spatial_checks=args.review_max_spatial_checks,
                                      spatial_max_delta_K=args.review_spatial_delta,
                                      solve_timeout=min(args.timeout, 120))
                         if args.llm_result_review else None)
    except ValueError as error:
        p.error(str(error))

    prompt = args.case / "prompt.txt"
    if not prompt.is_file():
        raise SystemExit(f"找不到 {prompt}")
    if not (args.case / "ref.gf").is_file():
        raise SystemExit(f"{args.case} 缺少参考解 ref.gf —— 先跑 reference.cpp")
    if review_policy is not None and review_policy.allow_mesh_changes:
        reference_meta = _read_meta(args.case / "ref.gf") or {}
        if reference_meta.get("problem") == "transient_heat" or initial_dsl is not None and initial_dsl.problem.type == "transient_heat":
            p.error("--review-allow-mesh 当前仅支持稳态，但 ref.meta 声明该用例为瞬态。"
                    "请移除此参数（瞬态可单独使用 --llm-result-review 审阅最坏步真实残差，"
                    "或结合 --accuracy-mode adaptive / --temporal-target-k）。尚未调用模型或求解器。")
    if not is_built(mfem_dir()):
        raise SystemExit(f"MFEM 未编译: {mfem_dir()}")

    reference_files = ("ref.gf", "ref.mesh", "ref.meta")
    reference_hashes = {name: hashlib.sha256((args.case / name).read_bytes()).hexdigest()
                        for name in reference_files if (args.case / name).is_file()}
    _load_env()
    # One directory per session, so a second k-run never overwrites the first's
    # artifacts and the runNN numbering stays unambiguous.
    out = args.output_dir or ROOT / "workspace" / f"repeat_{args.case.name}" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prompt_bytes = prompt.read_bytes()
    archived_prompt = out / "prompt.txt"
    archived_prompt.write_bytes(prompt_bytes)
    intent = archived_prompt.read_text(encoding="utf-8").strip()
    if initial_dsl is not None:
        (out / "initial_dsl.json").write_text(json.dumps(initial_dsl.normalized(), indent=2))
    (out / "experiment.json").write_text(json.dumps({
        "case": str(args.case.resolve()), "reference_tolerance": args.tol,
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "reference_files_sha256": reference_hashes,
        "accuracy_policy": policy.model_dump(), "repeats": args.repeats,
        "result_review_policy": review_policy.model_dump() if review_policy else None,
        "temperature": args.temperature, "probe": args.probe,
        'run_wall_timeout_s': args.run_timeout, 'solve_timeout_s': args.timeout,
        "entry": "fixed_dsl" if initial_dsl else "natural_language",
        "model_alias": os.getenv("ECNU_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        "repair_policy": args.repair_policy, "max_attempts": args.max_attempts,
        "max_sanity_attempts": args.max_sanity_attempts, "enable_sanity": not args.no_sanity,
        "include_state_snapshot": not args.no_state_snapshot,
        "initial_dsl_sha256": hashlib.sha256(args.initial_dsl.read_bytes()).hexdigest() if args.initial_dsl else None,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"用例     : {args.case}")
    print(f"NL       : {intent[:60]}{'…' if len(intent) > 60 else ''}")
    print(f"入口     : {'固定DSL，跳过NL解析' if initial_dsl else '自然语言解析'}；修复策略 {args.repair_policy}")
    print(f"重复     : {args.repeats} 次   参考误差判据 Max ≤ {args.tol:.2%} 量程")

    print(f"温度     : {args.temperature if args.temperature is not None else 'LLMClient 默认'}")
    print(f"ZZ       : {'关闭' if not policy.enabled else policy.mode}；目标 {policy.relative_target:.2%}，与参考误差判据独立")
    print(f"精度策略 : {policy.strategy or 'llm（兼容旧修复开关）'}；改进预算 {policy.max_attempts} 次")
    print(f'总限时   : 每轮 {args.run_timeout:g}s；单次求解 {args.timeout:g}s')
    print(f"结果审阅 : {'LLM（真实残差检查 + 求解器修复）' if review_policy else '关闭'}")
    if review_policy and review_policy.allow_mesh_changes:
        print(f"网格审阅 : 结构化网格调整 + 双网格验证；最大温差 ≤ {review_policy.spatial_max_delta_K:g} K")

    runs: list[dict[str, Any]] = []
    for i in range(1, args.repeats + 1):
        workdir = out / f"run{i:02d}"
        workdir.mkdir(exist_ok=True)
        print(f"\n  ── 第 {i}/{args.repeats} 次 ──", flush=True)
        try:
            r = _one_bounded(intent, workdir, args.temperature, args.timeout, run_timeout=args.run_timeout,
                           accuracy_policy=policy,
                           result_review_policy=review_policy, initial_dsl=initial_dsl,
                           repair_policy=args.repair_policy, max_attempts=args.max_attempts,
                           max_sanity_attempts=args.max_sanity_attempts, enable_sanity=not args.no_sanity,
                           include_state_snapshot=not args.no_state_snapshot)
        except Exception as e:  # noqa: BLE001  一次崩溃不该带走整轮统计
            r = {"status": "error", "halt_reason": f"{type(e).__name__}: {e}",
                 "attempts": 0, "parse_rounds": None, "asked": [],
                 "tool_calls": None, "assumptions": [], "dsl": None, "seconds": 0.0,
                 "accuracy_mode": policy.mode, "accuracy": None}
            r['accuracy_strategy'] = policy.strategy or 'llm'
            r.update(result_review_enabled=review_policy is not None,
                     result_review_status="error" if review_policy else "disabled")
        # Scoring is separate from running: a run can finish yet be unscorable
        # (nothing dumped, or a mesh that does not overlap the reference).
        try:
            r["score"] = _score_run(args.case, workdir, r, args.probe)
        except (ValueError, SystemExit) as e:
            r["score"] = None
            r["score_error"] = str(e)
            print(f"    (无法打分: {e})")
        runs.append(r)
        temporary = out / "summary.json.tmp"
        temporary.write_text(json.dumps(_serializable_runs(runs, args.tol),
                             indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(out / "summary.json")
        if r.get("halt_reason"):
            print(f"    停止原因: {r['halt_reason']}")
        print(f"    {r['status']}  "
              + (f"Max {r['score'].rel_max:.4%}" if r.get("score") else "无分数"))
        if r.get('status') == 'interrupted' or r.get('halt_reason') == 'run_cleanup_failed':
            break
        if r.get("halt_reason") == "result_review_unsupported_transient":
            # Older reference fields may have no metadata. Preserve the first
            # failed run, but do not spend more API calls on an unsupported mode.
            print("    结果审阅不支持该瞬态任务，停止剩余重复；请移除 --llm-result-review 后重新运行。")
            break

    _save_report(out, runs, args.tol)
    print(f"\n  明细 → {out / 'summary.json'}")
    print(f"  各次产物 → {out}/runNN/")
    if any(r.get('status') == 'interrupted' for r in runs):
        return 130
    if any(r.get('timed_out') or r.get('halt_reason') in ('worker_failed_or_invalid_result', 'run_cleanup_failed') for r in runs):
        return 1
    return 2 if any(r.get("halt_reason") == "result_review_unsupported_transient" for r in runs) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
