"""Real MFEM regression for case109's Neumann/repair bug, with no LLM calls.

Use the correct fixed DSL, preserve the prescribed mesh/order, audit against
the original 20 W load, and compare with the existing frozen P2 reference.
This verifies the implementation, not a new natural-language success rate.
"""
import asyncio
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import run_repair_loop
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import compile_cpp
from display.mfem_paraview_viewer import discover_frames, read_frame, scalar_values
from scripts.verify_electronics_cases import compare, run

# Existing solver VTU output uses six significant ASCII digits. Around 83 C
# its rounding step is 1e-4 K; this also allows the rounded point coordinates.
# This is an export consistency tolerance, separate from the field-error test.
PVD_TOLERANCE_K = 1e-4


async def verify(work: Path) -> dict:
    raw = json.loads((ROOT / "examples/steady_heat_stepped_pockets_3d.json").read_text())
    raw["domain"]["mesh"]["geo_file"] = str(ROOT / raw["domain"]["mesh"]["geo_file"])
    dsl = HeatDSL.from_dict(raw)
    policy = constrain_policy(AccuracyPolicy(), (ROOT / "case/case109/prompt.txt").read_text())
    candidate = work / "candidate"
    state = await run_repair_loop(dsl, None, candidate, name="solver", dump_solution=True,
                                  repair_policy="deterministic_only", max_attempts=0,
                                  accuracy_policy=policy)
    report = state["report"]
    (work / "run_report.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
    (work / "final_dsl.json").write_text(json.dumps(state["dsl"].normalized(), indent=2) + "\n")
    (work / "trace.json").write_text(json.dumps(state["trace"], ensure_ascii=False, indent=2) + "\n")
    if not report.ok or not state.get("phys") or not state["phys"].ok:
        raise RuntimeError(f"Solve/physical check failed: {work / 'run_report.json'}")

    source = ROOT / "case/case109/reference.cpp"
    ok, log, binary = compile_cpp(source)
    (work / "reference_compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    audit_dir = work / "physics_audit"
    audit_dir.mkdir()
    field = candidate / "case109.gf"
    run([binary, "-m", field.with_suffix(".mesh"), "-g", field],
        audit_dir, audit_dir / "run.log")
    audit = json.loads((audit_dir / "audit.json").read_text())
    reference = ROOT / "case/case109/ref.gf"
    error = compare(109, list(sample_grid(dsl.domain.size, 17)), reference, field)

    frames = discover_frames(candidate / "case109")
    frame = read_frame(frames[0])
    values, association = scalar_values(frame, "temperature")
    if association != "point" or not len(values) or not all(math.isfinite(v) for v in values):
        raise RuntimeError("Invalid exported temperatures")
    indices = sorted({i * (len(values) - 1) // 36 for i in range(37)})
    temperatures = probe_field(field.with_suffix(".mesh"), field, frame.points[indices].tolist())
    if any(v is None or not math.isfinite(v) for v in temperatures):
        raise RuntimeError("ParaView validation encountered missing/nonfinite field samples")
    export_error = max(abs(value - float(values[i])) for i, value in zip(indices, temperatures))
    checks = {
        "solver_converged": report.diag["converged"],
        "physical_check_passed": state["phys"].ok,
        "temperature_above_ambient": report.diag["T_min"] > 25,
        "no_false_physical_repair": state["attempts"] == 0,
        "input_dsl_preserved": state["dsl"].normalized() == dsl.normalized(),
        "original_geometry_and_20W_balance": True,  # auditor exits nonzero on failure
        "max_sample_error_below_0_1K": error["max_error_K"] < .1,
        "pvd_matches_gf": export_error < PVD_TOLERANCE_K,
    }
    result = {
        "case": 109, "llm_calls": 0,
        "scope": "Fixed-DSL implementation regression; not a rerun of the paired LLM experiment.",
        "passed": all(checks.values()), "checks": checks,
        "flow_status": state["status"], "halt_reason": state.get("halt_reason"),
        "trace": state["trace"], "physical_check": asdict(state["phys"]),
        "solver_diag": report.diag, "accuracy_policy": policy.model_dump(),
        "audit": audit, "reference_error": error,
        "reference_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (reference, reference.with_suffix(".mesh"))},
        "pvd": str(candidate / "case109/case109.pvd"),
        "pvd_max_sample_error_K": export_error,
        "pvd_tolerance_K": PVD_TOLERANCE_K,
    }
    (work / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main():
    parent = ROOT / "out"
    parent.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case109_boundary_fix_", dir=parent))
    print(f"Reports: {work}", flush=True)
    result = asyncio.run(verify(work))
    print(json.dumps({"passed": result["passed"], "checks": result["checks"],
                      "flow_status": result["flow_status"], "halt_reason": result["halt_reason"],
                      "reference_error": result["reference_error"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
