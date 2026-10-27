"""case112: real MFEM solves, post-solve review and independent analytic audit.

Default --offline uses an explicitly labelled rule baseline, no model calls.
--llm uses the configured model for each review, including the final acceptance.
--prepare-reference only generates case/case112/ref.mesh/ref.gf for repeat_case.py.
The oracle is evaluated only after the review loop ends, and is never sent to it.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import run_repair_loop
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.result_review import ReviewDecision, ReviewPolicy, run_result_review, save
from agent_mfem.runner import compile_cpp
from scripts.run_case111_adaptive import check_ascii

EXAMPLE = ROOT / "examples/steady_heat_result_review_3d.json"
CASE = ROOT / "case/case112"
POINTS = sample_grid([0.1, 0.04, 0.01], 11)
EXACT = [100 - 1000*x for x, _, _ in POINTS]
MAX_ERROR_K = 1e-4


def initial_dsl() -> HeatDSL:
    return HeatDSL.from_dict(json.loads(EXAMPLE.read_text()))


def prepare_reference(folder: Path) -> Path:
    """Compile the analytic oracle and export the standard ref pair, without API calls."""
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    cpp = folder / "reference.cpp"
    if cpp != CASE / "reference.cpp":
        shutil.copyfile(CASE / "reference.cpp", cpp)
    ok, log, binary = compile_cpp(cpp)
    (folder / "compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    proc = subprocess.run([str(binary)], cwd=folder, capture_output=True, text=True,
                          check=True, timeout=120)
    save(folder / "values.json", json.loads(proc.stdout))
    return binary


async def rule_review(dsl, evidence, history, policy) -> ReviewDecision:
    """A labelled deterministic comparison, never presented as an LLM decision."""
    if evidence["algebraic_acceptance"]:
        return ReviewDecision(action="accept", reason="固定规则：代数验收通过。",
                              evidence_ids=["E_residual", "E_field"], expected_effect="停止修改")
    return ReviewDecision(action="repair_solver", reason="固定规则：收紧停止容差并启用 Jacobi。",
                          evidence_ids=["E_solver", "E_residual"],
                          expected_effect="在同一网格上降低真实残差",
                          solver={"tol": min(dsl.numerics.solver.tol, 1e-11),
                                  "preconditioner": "jacobi", "max_iter": 1000})


def audit_field(folder: Path, oracle: Path) -> dict:
    mesh, field = folder / "case112.mesh", folder / "case112.gf"
    if not mesh.is_file() or not field.is_file():
        return {"passed": False, "reason": "missing field/mesh"}
    values = probe_field(mesh, field, POINTS)
    if any(t is None or not math.isfinite(t) for t in values):
        return {"passed": False, "reason": "missing/nonfinite probe"}
    errors = [abs(t-ref) for t, ref in zip(values, EXACT)]
    proc = subprocess.run([str(oracle), str(mesh), str(field)], capture_output=True, text=True)
    (folder / "oracle_stdout.log").write_text(proc.stdout)
    (folder / "oracle_stderr.log").write_text(proc.stderr)
    integral = json.loads(proc.stdout) if proc.returncode in (0, 1) else {"passed": False}
    pvd = folder / "case112/case112.pvd"
    pvd_check = check_ascii(pvd, field)
    return {"passed": max(errors) <= MAX_ERROR_K and integral["passed"],
            "samples": len(POINTS), "max_error_K": max(errors),
            "sample_rms_error_K": math.sqrt(sum(e*e for e in errors)/len(errors)),
            "integrated_error": integral, "ascii_pvd": pvd_check,
            "midpoint_C": probe_field(mesh, field, [[0.05, 0.02, 0.005]])[0]}


def make_collection(work: Path, rounds: list) -> None:
    dest = work / "pvd"
    dest.mkdir()
    root = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    collection = ET.SubElement(root, "Collection")
    for row in rounds:
        folder = work / "review" / row["directory"]
        original = folder / "case112/case112.pvd"
        if not original.is_file():
            continue
        for data in ET.parse(original).iter("DataSet"):
            target = original.parent / data.get("file")
            ET.SubElement(collection, "DataSet", timestep=str(row["index"]), group="", part="0",
                          file="../" + str(target.relative_to(work)))
    ET.indent(root)
    ET.ElementTree(root).write(dest / "case112_review.pvd", encoding="utf-8", xml_declaration=True)


async def execute(work: Path, *, use_llm: bool) -> dict:
    policy = ReviewPolicy()
    started = time.monotonic()
    with RunLogger(path=work / "llm") as logger:
        llm = LLMClient(logger=logger, temperature=None,
                        extra_body={"thinking": {"type": "disabled"}}) if use_llm else None
        source_files = [EXAMPLE, CASE / "prompt.txt", CASE / "reference.cpp", Path(__file__),
                        ROOT / "agent_mfem/result_review.py", ROOT / "agent_mfem/dsl/render.py",
                        ROOT / "agent_mfem/runner.py", ROOT / "agent_mfem/flow/pipeline.py"]
        save(work / "protocol.json", {
            "case": 112, "experiment_type": "controlled_loose_tolerance_injection",
            "entry": "fixed_dsl", "decision_source": "llm" if use_llm else "rules_baseline",
            "policy": policy.model_dump(), "model_alias": llm.model if llm else None,
            "base_url": llm._base_url if llm else None, "reference_visible_to_llm": False,
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in source_files}})
        reviewed = await run_result_review(initial_dsl(), work / "review", llm=llm, policy=policy,
                                            reviewer=None if use_llm else rule_review)
        usage = logger.summary()
    review_seconds = time.monotonic() - started

    # Healthy control, independently frozen. No change to the reviewed run.
    raw = initial_dsl().normalized()
    raw["numerics"]["solver"].update(tol=1e-11, preconditioner="jacobi", max_iter=1000)
    healthy = await run_result_review(HeatDSL.from_dict(raw), work / "healthy_control",
                                      policy=policy, reviewer=rule_review)
    # The old completion/physical checks alone. Disable spatial AMR explicitly:
    # this is NOT a comparison against all existing accuracy/adaptation features.
    base = work / "completion_baseline"
    state = await run_repair_loop(initial_dsl(), None, base, max_attempts=0,
                                  repair_policy="deterministic_only", dump_solution=True,
                                  accuracy_policy=AccuracyPolicy(enabled=False))
    save(base / "run_report.json", asdict(state["report"]))
    save(base / "trace.json", state["trace"])

    # Only now load/compile the oracle. Online decisions cannot see these errors.
    ref = work / "reference"
    binary = prepare_reference(ref)
    evaluations = [audit_field(work / "review" / r["directory"], binary) for r in reviewed["rounds"]]
    healthy_audit = audit_field(work / "healthy_control/solve_00", binary)
    baseline_audit = audit_field(base, binary)
    make_collection(work, reviewed["rounds"])
    first = reviewed["rounds"][0]
    accepted = reviewed["accepted_round"]
    checks = {
        "initial_program_finished_and_reported_convergence": first["evidence"]["E_execution"]["ok"]
            and first["evidence"]["E_solver"]["reported_converged"] is True,
        "initial_passes_basic_physical_check": first["evidence"]["E_field"]["basic_physical_check"]["ok"],
        "initial_rejected_by_independent_residual": not first["evidence"]["E_residual"]["passed"],
        "initial_rejected_by_hidden_oracle": not evaluations[0]["passed"],
        "review_triggered_actual_repair": reviewed["repairs"] > 0 and len(evaluations) > 1,
        "review_accepts_recomputed_result": reviewed["status"] == "accepted",
        "accepted_field_passes_hidden_oracle": accepted is not None and evaluations[accepted]["passed"],
        "all_rounds_preserve_problem_and_mesh": all(r["problem_preserved"] for r in reviewed["rounds"])
            and len({r["artifacts_sha256"].get("case112.mesh") for r in reviewed["rounds"]}) == 1,
        "healthy_control_unchanged_and_correct": healthy["status"] == "accepted" and healthy["repairs"] == 0
            and healthy_audit["passed"],
        "completion_only_baseline_misses_error": state["status"] == "done" and not baseline_audit["passed"],
    }
    result = {"case": 112, "workdir": str(work), "decision_source": "llm" if use_llm else "rules_baseline",
              "review_seconds": review_seconds, "total_seconds": time.monotonic() - started,
              "usage": usage, "policy": policy.model_dump(), "review": reviewed,
              "offline_evaluation": evaluations, "healthy_control": healthy,
              "healthy_audit": healthy_audit, "completion_baseline": {
                  "status": state["status"], "accuracy_disabled": True, "audit": baseline_audit},
              "oracle": {"formula": "T=100-1000*x", "max_error_K": MAX_ERROR_K,
                         "true_midpoint_C": 50, "through_power_W": 20},
              "checks": checks, "passed": all(checks.values())}
    save(work / "result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--llm", action="store_true", help="call configured ECNU/OpenAI service")
    modes.add_argument("--offline", action="store_true", help="rules baseline, zero API calls (default)")
    modes.add_argument("--prepare-reference", action="store_true",
                       help="generate case/case112/ref.mesh, ref.gf and ASCII PVD; zero API calls")
    args = parser.parse_args()
    if args.prepare_reference:
        prepare_reference(CASE)
        print(f"参考网格: {CASE / 'ref.mesh'}")
        print(f"参考解: {CASE / 'ref.gf'}")
        print("参考温度: 中心 50°C；解析式 T=100-1000*x（x 单位 m）。未调用模型。")
        return 0
    parent = ROOT / "out"
    parent.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case112_review_", dir=parent)).resolve()
    print(f"case112: {work}", flush=True)
    result = asyncio.run(execute(work, use_llm=args.llm))
    for key, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} {key}")
    print(f"Results: {work / 'result.json'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
