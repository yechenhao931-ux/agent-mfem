"""Batch-run the Heat subset of PDEAgent-Bench v2 through Agent-MFEM."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy, constrain_input_dsl
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import run_from_intent, run_repair_loop
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.result_review import json_safe
from agent_mfem.runner import is_built, mfem_dir
from scripts.pdeagent_heat_inputs import heat_dsl, heat_prompt, public_heat_input, select_heat_cases
from scripts.pdeagent_heat_reference import evaluate_temperature, run_dolfinx_oracle, sample_temperature


def save_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(json_safe(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def evaluation_gates(row: dict, case: dict, oracle: dict | None, jobs: int) -> dict:
    """Compare measured results with calibration budgets in the adapted MFEM run."""
    if not oracle or row["evaluation"]["status"] != "scored":
        return {}
    config = case.get("evaluation_config", {})
    scale = config.get("time_tolerance", config.get("tolerance", 1.2))
    target = float(oracle["time"]) * float(scale)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("invalid DOLFINx runtime calibration")
    seconds = row["execute_seconds"]
    runtime_pass = seconds <= target if jobs == 1 and seconds is not None else None
    accuracy_pass = row["evaluation"].get("accuracy_pass")
    return {
        "time_target_seconds": target,
        "runtime_pass": runtime_pass,
        "adapted_pass": accuracy_pass and runtime_pass
        if accuracy_pass is not None and runtime_pass is not None else None,
    }


async def run_case(case: dict, mode: str, work: Path, args: argparse.Namespace,
                   dataset_sha256: str, oracle: dict | None) -> dict:
    work.mkdir(parents=True)
    row = {"case_id": case["id"], "mode": mode, "status": "error", "flow_completed": False}
    start = time.monotonic()
    try:
        public = public_heat_input(case)
        row["dimension"] = public["dimension"]
        save_json(work / "public_input.json", public)
        timeout = float(case.get("evaluation_config", {}).get("timeout_sec", 300))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("evaluation timeout must be finite and positive")
        policy = AccuracyPolicy(mode=args.accuracy_mode, strategy="p_first", max_dofs=80_000,
                                allow_time_step_change=False, temporal_adapt=False)
        options = dict(name="candidate", timeout=timeout, accuracy_policy=policy,
                       repair_policy="deterministic_only", dump_solution=True)

        if mode == "nl":
            prompt = heat_prompt(public)
            (work / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
            with RunLogger(path=work / "llm") as logger:
                client = LLMClient(logger=logger, temperature=0.0)
                row["model"] = client.model
                try:
                    state = await asyncio.wait_for(run_from_intent(
                        prompt, client, work, save_parsed_dsl=True,
                        ask_user=lambda _: "采用公开题面给定的物理条件，离散参数允许自行选择。",
                        **options,
                    ), timeout=timeout)
                finally:
                    row.update(logger.usage_summary(), llm_requests=logger.turns)
        else:
            raw = heat_dsl(public)
            if args.accuracy_mode == "report":
                options["accuracy_policy"] = constrain_input_dsl(policy, raw)
            dsl = HeatDSL.from_dict(raw)
            state = await run_repair_loop(dsl, None, work, **options)

        row.update(status=state["status"], flow_completed=state["status"] == "done",
                   flow_seconds=time.monotonic() - start, halt_reason=state.get("halt_reason"),
                   trace=state["trace"], last_run_seconds=state.get("last_run_seconds"),
                   accuracy_history=state.get("accuracy_history", []))
        if (status_code := state.get("parse_error_status")) is not None:
            row["api_status"] = status_code
        if (accuracy := state.get("accuracy")) is not None:
            row["spatial_accuracy"] = accuracy.as_dict()
        if (report := state.get("report")) is not None:
            (work / "stdout.log").write_text(report.stdout, encoding="utf-8")
            (work / "stderr.log").write_text(report.compile_log + report.stderr, encoding="utf-8")
            row.update(compile_seconds=report.compile_seconds, execute_seconds=report.execute_seconds,
                       solver_converged=(report.diag or {}).get("converged"))
        if (final_dsl := state.get("dsl")) is not None:
            save_json(work / "healed.json", final_dsl.normalized())
            row.update(mesh=final_dsl.domain.mesh.resolution, refine=final_dsl.domain.mesh.refine,
                       order=final_dsl.numerics.fem.order)
        if row["flow_completed"]:
            config = final_dsl.numerics.time
            if final_dsl.problem.type != "transient_heat" or config is None:
                row["evaluation"] = {"status": "wrong_problem_type"}
            else:
                reached = config.dt * int(config.t_end / config.dt + 0.5)
                row.update(dt=config.dt, final_time=reached)
                if not math.isclose(reached, public["t_end"], rel_tol=1e-10, abs_tol=1e-12):
                    row["evaluation"] = {"status": "wrong_final_time", "expected": public["t_end"]}
                else:
                    name = final_dsl.output.name
                    field = sample_temperature(case, work / f"{name}.mesh", work / f"{name}.gf",
                                               work / "solution.npz")
                    row["evaluation"] = evaluate_temperature(case, field, dataset_sha256=dataset_sha256,
                                                             oracle=oracle)
                    row.update(evaluation_gates(row, case, oracle, args.jobs))
    except Exception as exc:
        row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
    row.setdefault("flow_seconds", time.monotonic() - start)
    row.setdefault("evaluation", {"status": "not_run"})
    save_json(work / "result.json", row)
    return row


def write_summary(output: Path, rows: list[dict], metadata: dict) -> None:
    by_mode = {}
    for mode in metadata["modes"]:
        group = [row for row in rows if row["mode"] == mode]
        scored = [row["evaluation"]["relative_l2"] for row in group
                  if row["evaluation"]["status"] == "scored" and row["evaluation"]["relative_l2"] is not None]
        tokens = [row["total_tokens"] for row in group if row.get("total_tokens") is not None]
        measured = [row["flow_seconds"] for row in group if row.get("flow_seconds") is not None]
        by_mode[mode] = {
            "requested": len(metadata["case_ids"]), "reported": len(group),
            "flow_completed": sum(row["flow_completed"] for row in group),
            "status_counts": dict(Counter(row["status"] for row in group)),
            "evaluation_counts": dict(Counter(row["evaluation"]["status"] for row in group)),
            "median_relative_l2": statistics.median(scored) if scored else None,
            "median_flow_seconds": statistics.median(measured) if measured else None,
            "adapted_passed": sum(row.get("adapted_pass") is True for row in group),
            "adapted_evaluated": sum(row.get("adapted_pass") is not None for row in group),
            "reported_api_tokens": sum(tokens) if tokens else None,
            "complete_api_usage_runs": sum(row.get("usage_complete") is True for row in group),
        }
    save_json(output / "summary.json", {**metadata, "by_mode": by_mode, "rows": rows})

    columns = ("case_id", "mode", "dimension", "status", "flow_completed", "order", "mesh", "dt",
               "flow_seconds", "compile_seconds", "execute_seconds", "llm_requests", "total_tokens",
               "evaluation_status", "reference_kind", "relative_l2", "absolute_l2", "max_error",
               "accuracy_target", "accuracy_pass", "time_target_seconds", "runtime_pass", "adapted_pass")
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            evaluation = row["evaluation"]
            values = {**row, **evaluation, "status": row["status"], "evaluation_status": evaluation["status"]}
            writer.writerow({column: values.get(column) for column in columns})
    temporary.replace(output / "summary.csv")


async def run_batch(args: argparse.Namespace, cases: list[dict], output: Path, dataset_sha256: str) -> dict:
    modes = ("dsl", "nl") if args.mode == "both" else (args.mode,)
    case_ids = [case["id"] for case in cases]
    metadata = {"dataset": str(args.benchmark / "data/benchmark_v2.jsonl"),
                "dataset_sha256": dataset_sha256, "case_ids": case_ids, "modes": list(modes),
                "accuracy_mode": args.accuracy_mode, "jobs": args.jobs,
                "timing_scope": "local MFEM executable including requested output and diagnostics"}
    semaphore = asyncio.Semaphore(args.jobs)
    results: dict[tuple[str, str], dict] = {}
    api_auth_error = None

    def checkpoint() -> None:
        write_summary(output, [results[key] for case_id in case_ids for mode in modes
                               if (key := (case_id, mode)) in results], metadata)

    async def run_group(case: dict) -> None:
        nonlocal api_auth_error
        async with semaphore:
            reference = None
            oracle_error = None
            if args.oracle_python:
                oracle_dir = output / "oracle" / case["id"]
                oracle_dir.mkdir(parents=True)
                try:
                    reference = await asyncio.to_thread(run_dolfinx_oracle, case, python=args.oracle_python,
                                                        checkout=args.benchmark, workdir=oracle_dir)
                    save_json(oracle_dir / "reference.json", reference)
                except Exception as exc:
                    oracle_error = str(exc)
                    save_json(oracle_dir / "error.json", {"error": oracle_error})
            for mode in modes:
                work = output / mode / case["id"]
                if mode == "nl" and api_auth_error:
                    work.mkdir(parents=True)
                    row = {"case_id": case["id"], "mode": mode,
                           "dimension": public_heat_input(case)["dimension"],
                           "status": "skipped_api_auth", "flow_completed": False,
                           "reason": api_auth_error, "evaluation": {"status": "not_run"}}
                    save_json(work / "result.json", row)
                else:
                    row = await run_case(case, mode, work, args, dataset_sha256, reference)
                    if mode == "nl" and row.get("api_status") == 401 and not api_auth_error:
                        api_auth_error = row.get("halt_reason") or "API authentication failed (401)"
                        print(f"NL authentication failed. Remaining NL requests will be skipped: {api_auth_error}",
                              flush=True)
                if oracle_error is not None:
                    row["oracle_error"] = oracle_error
                    save_json(work / "result.json", row)
                results[case["id"], mode] = row
                checkpoint()
                error = row["evaluation"].get("relative_l2")
                detail = f"L2={error:.6g}" if error is not None else row["evaluation"]["status"]
                print(f"{len(results):3}/{len(cases) * len(modes)}  {mode:3}  {case['id']}: "
                      f"{row['status']}  {detail}", flush=True)

    checkpoint()
    await asyncio.gather(*(run_group(case) for case in cases))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT.parent / "pde-agent-bench",
                        help="path to the PDEAgent-Bench checkout")
    parser.add_argument("--mode", choices=("dsl", "nl", "both"), default="dsl",
                        help="fixed DSL, actual natural-language agent, or both (default: dsl)")
    parser.add_argument("--dim", type=int, choices=(2, 3), help="filter by spatial dimension")
    parser.add_argument("--cases", nargs="+", metavar="ID", help="run specific Heat case IDs")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--accuracy-mode", choices=("report", "adaptive"), default="report")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent case groups (default: 1)")
    parser.add_argument("--oracle-python", metavar="PYTHON", help="optional Python with native DOLFINx")
    args = parser.parse_args()
    args.benchmark = args.benchmark.resolve()
    dataset = args.benchmark / "data/benchmark_v2.jsonl"
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        cases = select_heat_cases(dataset, dimension=args.dim, case_ids=args.cases)
        dataset_sha256 = hashlib.sha256(dataset.read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not cases:
        parser.error("no Heat cases selected")
    if not is_built(mfem_dir()):
        parser.error(f"MFEM build not found at {mfem_dir()}; set MFEM_DIR to the MFEM checkout")
    if args.mode in ("nl", "both") and not LLMClient()._api_key:
        parser.error("nl mode requires a configured API key")
    if args.output:
        output = args.output.resolve()
        try:
            output.mkdir(parents=True)
        except OSError as exc:
            parser.error(str(exc))
    else:
        parent = ROOT / "workspace/pdeagent_heat"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="run_", dir=parent))
    print(f"{len(cases)} Heat cases · {args.mode} · {output}", flush=True)
    results = asyncio.run(run_batch(args, cases, output, dataset_sha256))
    stats = json.loads((output / "summary.json").read_text(encoding="utf-8"))["by_mode"]
    for mode, counts in stats.items():
        print(f"{mode}: flow {counts['flow_completed']}/{counts['requested']} · {counts['evaluation_counts']}")
    print(output / "summary.json", flush=True)
    return int(any(row["status"] != "done" for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
