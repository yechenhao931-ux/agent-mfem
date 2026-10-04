"""Controlled runtime fault injection, not an LLM natural-error benchmark.

Compare healthy / injected without repair / injected with H-tier repair.
No API credentials or LLM calls are needed. All artifacts use a fresh directory.
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import run_repair_loop
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import is_built, mfem_dir

FIXTURE = ROOT / "demo/faulty/L2_solver_budget.json"
# Fixed from the written physical contract, never from a candidate DSL.
POINTS = sample_grid([0.1, 0.1], 25)
EXACT = [100.0 - 800.0 * x for x, _ in POINTS]
MAX_ERROR_K = 1e-5  # Q1 represents this linear solution exactly (up to solver error).


def field_error(values: list[float | None]) -> dict:
    if len(values) != len(EXACT) or any(v is None or not math.isfinite(v) for v in values):
        return {"passed": False, "reason": "missing or nonfinite samples"}
    errors = [abs(v - ref) for v, ref in zip(values, EXACT)]
    maximum = max(errors)
    return {"passed": maximum <= MAX_ERROR_K, "samples": len(values),
            "max_error_K": maximum,
            "rms_error_K": math.sqrt(sum(e * e for e in errors) / len(errors))}


def only_budget_changed(before: dict, after: dict) -> bool:
    expected = copy.deepcopy(before)
    expected["numerics"]["solver"]["max_iter"] = 1000
    return after == expected and before["numerics"]["solver"]["max_iter"] == 2


async def verify(out: Path) -> dict:
    """Run all three arms, keeping snapshots and reports separate."""
    faulty = HeatDSL.from_dict(json.loads(FIXTURE.read_text(encoding="utf-8")))
    healthy_raw = faulty.normalized()
    healthy_raw["numerics"]["solver"]["max_iter"] = 1000
    specs = [("healthy", healthy_raw, 0),
             ("fault_no_repair", faulty.normalized(), 0),
             ("fault_with_repair", faulty.normalized(), 1)]
    runs = {}
    for label, raw, budget in specs:
        work = out / label
        work.mkdir(parents=True, exist_ok=False)
        (work / "input.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        state = await run_repair_loop(
            HeatDSL.from_dict(copy.deepcopy(raw)), None, work,
            max_attempts=budget, repair_policy="deterministic_only",
            llm_diagnose=False, enable_sanity=True, dump_solution=True,
            ask_confirm=lambda changes, rationale: True, name="solver_budget", timeout=120,
        )
        final = state["dsl"].normalized()
        report = state["report"]
        oracle = {"passed": False, "reason": "run did not complete"}
        if report.phase == "done":
            oracle = field_error(probe_field(
                work / "solver_budget.mesh", work / "solver_budget.gf", POINTS))
        diagnosis = state.get("diagnosis")
        runs[label] = {
            "status": state["status"], "halt_reason": state.get("halt_reason"),
            "attempts": state["attempts"], "sanity_attempts": state.get("sanity_attempts", 0),
            "repair_tier": state.get("repair_tier"), "ladder_step": state.get("ladder_step"),
            "diagnosis": asdict(diagnosis) if diagnosis else None,
            "trace": state["trace"], "report": asdict(report), "oracle": oracle,
            "final_dsl": final,
        }
        (work / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
        (work / "assessment.json").write_text(
            json.dumps(runs[label], indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    clean, broken, repaired = (runs[name] for name, _, _ in specs)
    checks = {
        "healthy_converges_without_repair": clean["status"] == "done" and clean["attempts"] == 0,
        "healthy_matches_exact_solution": clean["oracle"]["passed"],
        "injected_solver_actually_ran": broken["report"]["phase"] == "done",
        "injected_solver_did_not_converge": (broken["report"]["diag"] or {}).get("converged") is False,
        "injected_failure_detected": (broken["diagnosis"] or {}).get("klass") == "not_converged",
        "no_repair_halts": broken["status"] == "halt" and broken["attempts"] == 0,
        "faulty_field_rejected": not broken["oracle"]["passed"],
        "one_H_repair_succeeds": repaired["status"] == "done" and repaired["attempts"] == 1
            and repaired["repair_tier"] == "H" and repaired["ladder_step"] == "raise_iteration_budget",
        "only_iteration_budget_changed": only_budget_changed(faulty.normalized(), repaired["final_dsl"]),
        "healthy_configuration_preserved": clean["final_dsl"] == healthy_raw,
        "repaired_matches_exact_solution": repaired["oracle"]["passed"],
        "sanity_did_not_repair_away_fault": all(r["sanity_attempts"] == 0 for r in runs.values()),
    }
    result = {"experiment_type": "controlled_fault_injection", "llm_calls": 0,
              "fault": {"path": "numerics.solver.max_iter", "healthy": 1000, "injected": 2},
              "oracle": {"formula": "T(x,y)=100-800*x", "max_error_K": MAX_ERROR_K,
                         "samples": len(POINTS)},
              "checks": checks, "passed": all(checks.values()), "runs": runs}
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return result


def main() -> int:
    if not is_built(mfem_dir()):
        print(f"MFEM 未构建: {mfem_dir()}", file=sys.stderr)
        return 2
    parent = ROOT / "workspace" / "repair_solver_budget"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run_", dir=parent))
    print(f"故障注入实验（不调用 LLM），产物目录: {out}", flush=True)
    result = asyncio.run(verify(out))
    for label, row in result["runs"].items():
        print(f"{label}: {row['status']}, repairs={row['attempts']}, oracle={row['oracle']}")
    for name, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    print(f"结果: {out / 'summary.json'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
