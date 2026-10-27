"""Real-LLM case115 repetitions: solver-only versus solver + mesh review.

Fixed DSL isolates repair ability. The common reference audit runs afterwards
and is never included in model requests. No scripted repair decisions.
"""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_mfem.dsl import HeatDSL
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.result_review import ReviewPolicy, run_result_review, save
from scripts.repeat_case import _load_env


def summarize(rows):
    summary = {}
    for arm in ("solver_only", "solver_and_mesh"):
        selected = [r for r in rows if r["arm"] == arm]
        if not selected:
            continue
        totals = [r["usage"].get("total_tokens") for r in selected]
        summary[arm] = {"runs": len(selected),
            "accepted": sum(r.get("status") == "accepted" for r in selected),
            "common_reference_pass": sum(r.get("reference", {}).get("passed", False) for r in selected),
            "experiment_success": sum(r.get("experiment_success", False) for r in selected),
            "mean_seconds": statistics.mean(r["seconds"] for r in selected),
            "mean_reported_tokens": statistics.mean(t for t in totals if t is not None) if any(t is not None for t in totals) else None,
            "usage_complete": all(r["usage"].get("usage_complete", False) for r in selected)}
    return summary


def audit(dsl, folder, reference):
    points = sample_grid(dsl.domain.size, 81, origin=dsl.domain.origin)
    values = probe_field(folder/f"{dsl.output.name}.mesh", folder/f"{dsl.output.name}.gf", points, timeout=120)
    if len(values) != len(reference) or any(v is None or not math.isfinite(v) for v in values):
        return {"passed": False, "reason": "missing_or_nonfinite_samples"}
    delta = [abs(a-b) for a,b in zip(values, reference)]
    return {"passed": max(delta) <= .4, "max_error_K": max(delta),
            "rms_error_K": math.sqrt(sum(v*v for v in delta)/len(delta)), "limit_K": .4,
            "samples": len(delta), "visible_to_llm": False}


async def run(args, work):
    _load_env()
    dsl = HeatDSL.model_validate_json((ROOT/"examples/steady_heat_thin_strip_2d.json").read_text())
    points = sample_grid(dsl.domain.size, 81, origin=dsl.domain.origin)
    reference = probe_field(ROOT/"case/case115/ref.mesh", ROOT/"case/case115/ref.gf", points, timeout=120)
    if len(reference) != len(points) or any(v is None or not math.isfinite(v) for v in reference):
        raise ValueError("invalid independent reference")
    prototype = LLMClient(temperature=args.temperature)
    policy = ReviewPolicy(max_repairs=4, max_iterations=5000, max_review_calls=8,
                          review_timeout=60, max_spatial_checks=3, spatial_max_delta_K=.1)
    protocol = {"case": "case115", "entry": "fixed_initial_dsl",
        "initial_dsl": dsl.normalized(), "pre_run_sanity_repair": False,
        "model": prototype.model, "temperature": args.temperature, "repeats": args.repeats,
        "base_policy": policy.model_dump(), "arm_difference": "allow_mesh_changes only; mesh arm additionally requires two-grid verification",
        "common_success": "accepted AND independent reference max error <= 0.4 K",
        "reference_visible_to_llm": False, "order": "alternate first arm each repetition",
        "code_sha256": {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ("agent_mfem/result_review.py", "agent_mfem/spatial_review.py", "agent_mfem/llm/client.py")}}
    if (work/"protocol.json").exists():
        if json.loads((work/"protocol.json").read_text()) != protocol:
            raise ValueError("cannot resume with a different protocol/model/code")
    else:
        save(work/"protocol.json", protocol)
    print(f"Model: {prototype.model}; temperature={args.temperature}; output={work}", flush=True)
    rows = json.loads((work/"runs.json").read_text()) if (work/"runs.json").exists() else []
    for index in range(1, args.repeats+1):
        arms = ("solver_only", "solver_and_mesh") if index % 2 else ("solver_and_mesh", "solver_only")
        for arm in arms:
            if any(row["repeat"] == index and row["arm"] == arm for row in rows):
                print(f"REUSE completed {index}/{args.repeats} {arm}", flush=True)
                continue
            folder = work/f"run{index:02d}_{arm}"
            folder.mkdir()
            row = {"repeat": index, "arm": arm, "directory": str(folder.relative_to(work))}
            started = time.monotonic()
            print(f"START {index}/{args.repeats} {arm}", flush=True)
            with RunLogger(path=folder/"llm") as logger:
                client = LLMClient(temperature=args.temperature, logger=logger)
                try:
                    result = await run_result_review(dsl.model_copy(deep=True), folder/"review", llm=client,
                        policy=policy.model_copy(update={"allow_mesh_changes": arm == "solver_and_mesh"}), name="solver")
                    row.update({k:result.get(k) for k in
                        ("status", "reason", "repairs", "review_calls", "spatial_checks", "rollbacks", "selected_round", "error")})
                    selected = result.get("selected_round")
                    if selected is not None:
                        solution = folder/"review"/result["rounds"][selected]["directory"]
                        chosen = HeatDSL.model_validate_json((solution/"dsl.json").read_text())
                        try:
                            row["reference"] = audit(chosen, solution, reference)
                        except Exception as exc:
                            row["reference"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
                    row["trajectory"] = [{"round": x["index"], "solver": x["solver"],
                        "mesh": x["mesh_resolution"], "outcome": x["outcome"],
                        "residual": x["evidence"]["E_residual"]["relative"],
                        "spatial": x["evidence"]["E_spatial"], "seconds": x["seconds"]} for x in result["rounds"]]
                except Exception as exc:
                    row.update(status="error", reason="experiment_exception", error=f"{type(exc).__name__}: {exc}")
                finally:
                    row["usage"] = logger.usage_summary()
            row["seconds"] = time.monotonic()-started
            row["experiment_success"] = row.get("status") == "accepted" and row.get("reference", {}).get("passed", False)
            rows.append(row)
            save(folder/"result.json", row)
            save(work/"runs.json", rows)
            save(work/"summary.json", summarize(rows))
            print(f"END {arm}: {row.get('status')} {row.get('reason')}; reference={row.get('reference')}; "
                  f"tokens={row['usage'].get('total_tokens')}; seconds={row['seconds']:.1f}", flush=True)
            if "APIConnectionError" in (row.get("error") or "") or "Missing API key" in (row.get("error") or ""):
                print("STOP: transport/configuration failure; experiment is incomplete", flush=True)
                return 75
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--resume", type=Path, help="Resume completed repetitions without rerunning or changing the frozen protocol")
    args = p.parse_args()
    if args.repeats < 1 or not math.isfinite(args.temperature):
        p.error("invalid repetitions/temperature")
    (ROOT/"out").mkdir(exist_ok=True)
    if args.resume and not (args.resume/"protocol.json").is_file():
        p.error("resume directory has no protocol.json")
    work = args.resume.resolve() if args.resume else Path(tempfile.mkdtemp(prefix="case115_llm_comparison_", dir=ROOT/"out"))
    return asyncio.run(run(args, work))


if __name__ == "__main__":
    raise SystemExit(main())
