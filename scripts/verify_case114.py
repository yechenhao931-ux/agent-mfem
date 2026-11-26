"""High-contrast heat case: independent reference and scripted solver screening.

Default is offline. --llm isolates the existing reviewer on the fixed initial DSL;
it does not prescribe the offline action sequence or expose reference fields.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.probe import probe_field
from agent_mfem.result_review import ReviewPolicy, evidence_for, run_result_review, save, signature
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.compare_fields import score
from display.mfem_paraview_viewer import discover_frames, read_frame, scalar_values

CASE = ROOT / "case/case114"
EXAMPLE = ROOT / "examples/steady_heat_high_contrast_inclusions_2d.json"
POLICY = ReviewPolicy(max_repairs=4)
FIELD_LIMIT = .005  # Engineering sampling threshold, not a certified bound.
VARIANTS = (("initial", "cg", 1000, 1e-8), ("more_iterations", "cg", 5000, 1e-8),
            ("gmres", "gmres", 5000, 1e-8), ("tight_cg", "cg", 5000, 1e-10))


def initial_dsl() -> HeatDSL:
    return HeatDSL.model_validate_json(EXAMPLE.read_text())


def variant_dsl(method: str, iterations: int, tolerance: float) -> HeatDSL:
    raw = initial_dsl().normalized()
    raw["numerics"]["solver"].update(type=method, max_iter=iterations, tol=tolerance)
    return HeatDSL.model_validate(raw)


def field_error(reference: Path, candidate: Path) -> dict:
    result = score(reference, candidate, probe=81)
    return {"relative_max": result.rel_max, "max_K": result.max, "rms_K": result.rms,
            "span_K": result.span, "limit": FIELD_LIMIT, "passed": result.rel_max <= FIELD_LIMIT}


def check_export(folder: Path) -> dict:
    pvd = folder / "case114/case114.pvd"
    frames = discover_frames(pvd)
    vtk = list(pvd.parent.rglob("*.vtu"))
    if len(frames) != 1 or not vtk:
        raise ValueError("Missing steady ParaView output")
    for path in vtk:
        arrays = list(ET.parse(path).iter("DataArray"))
        if not arrays or any(a.get("format") != "ascii" for a in arrays):
            raise ValueError("Expected ASCII VTU arrays")
    frame = read_frame(frames[0])
    values, association = scalar_values(frame, "temperature")
    if association != "point" or not len(values) or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid exported temperatures")
    indices = sorted({i * (len(values)-1) // 36 for i in range(37)})
    # VTK coordinates are always xyz, while this case's MFEM mesh is 2D.
    samples = probe_field(folder / "case114.mesh", folder / "case114.gf",
                          frame.points[indices, :2].tolist())
    if any(t is None or not math.isfinite(t) for t in samples):
        raise ValueError("Missing GF samples at VTU points")
    error = max(abs(t-float(values[i])) for t, i in zip(samples, indices))
    # ASCII VTK coordinates/values have six significant digits. Record this
    # comparison, but use the lossless GF for scientific accuracy acceptance.
    return {"passed": True, "checked_points": len(indices), "max_GF_difference_K": error,
            "scope": "ASCII structure and finite temperatures; rounded coordinates are diagnostic only"}


def verify(work: Path) -> dict:
    errors = [i.as_dict() for i in sanity_check(initial_dsl()).issues if i.level == "error"]
    if errors:
        raise ValueError(errors)
    shutil.copy2(CASE / "reference.cpp", work / "reference_solver.cpp")
    ok, log, binary = compile_cpp(work / "reference_solver.cpp")
    (work / "compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    refs = {}
    for label, n in (("reference", 160), ("reference_fine", 240)):
        folder = work / label
        folder.mkdir()
        print(f"Independent reference: {n} x {n}, Q2", flush=True)
        proc = subprocess.run([str(binary), "-n", str(n)], cwd=folder,
                              capture_output=True, text=True, timeout=180)
        (folder / "stdout.log").write_text(proc.stdout)
        (folder / "stderr.log").write_text(proc.stderr)
        if proc.returncode:
            raise RuntimeError(f"{label}: {proc.stderr}\n{proc.stdout}")
        refs[label] = json.loads(proc.stdout)
    change = field_error(work / "reference_fine", work / "reference")
    rows = []
    frozen = signature(initial_dsl(), exclude_solver=True)
    for label, method, iterations, tolerance in VARIANTS:
        dsl = variant_dsl(method, iterations, tolerance)
        folder = work / label
        print(f"Offline scripted configuration: {label}", flush=True)
        # Keep executable stem distinct from the ParaView collection directory.
        run = probe_dsl(dsl, folder, name="solve", timeout=120, dump_solution=True, max_dofs=200000)
        save(folder / "dsl.json", dsl.normalized())
        save(folder / "run_report.json", asdict(run))
        evidence = evidence_for(run, dsl, POLICY)
        save(folder / "evidence.json", evidence)
        row = {"name": label, "solver": dsl.numerics.solver.model_dump(), "evidence": evidence,
               "problem_preserved": signature(dsl, exclude_solver=True) == frozen}
        if run.ok and (folder / "case114.gf").is_file():
            row["field_error"] = field_error(work / "reference_fine", folder)
            row["paraview"] = check_export(folder)
        rows.append(row)
        save(work / "screening.json", rows)
        print(f"  residual={evidence['E_residual']['relative']} accepted={evidence['algebraic_acceptance']}", flush=True)
    checks = {
        "reference_refinement": change["passed"],
        "initial_nonconvergence": rows[0]["evidence"]["E_solver"]["reported_converged"] is False,
        "internal_convergence_not_acceptance": rows[1]["evidence"]["E_solver"]["reported_converged"] is True
            and not rows[1]["evidence"]["algebraic_acceptance"],
        "gmres_not_accepted": not rows[2]["evidence"]["algebraic_acceptance"],
        "final_algebraic_acceptance": rows[3]["evidence"]["algebraic_acceptance"],
        "final_field_accuracy": rows[3].get("field_error", {}).get("passed", False),
        "fixed_non_solver_model": all(row["problem_preserved"] for row in rows),
    }
    return {"case": "case114", "decision_source": "offline_scripted_screening", "llm_calls": 0,
            "policy": POLICY.model_dump(), "reference_refinement": change, "references": refs,
            "rounds": rows, "checks": checks, "passed": all(checks.values())}


async def llm_experiment(work: Path) -> dict:
    from agent_mfem.llm import LLMClient
    from agent_mfem.observability import RunLogger
    save(work / "protocol.json", {"case": "case114", "entry": "fixed_dsl",
         "reference_visible_to_llm": False, "prescribed_repair_sequence": False,
         "policy": POLICY.model_dump()})
    with RunLogger(path=work / "llm") as logger:
        llm = LLMClient(logger=logger)
        result = await run_result_review(initial_dsl(), work / "review", llm=llm,
                                         policy=POLICY, name="solve", max_dofs=200000)
        result["usage"] = logger.summary()
    # Independent field scoring happens only after the agent has stopped.
    accepted = result.get("accepted_round")
    if accepted is not None and (CASE / "ref.gf").is_file() and (CASE / "ref.mesh").is_file():
        folder = work / "review" / result["rounds"][accepted]["directory"]
        result["field_error"] = field_error(CASE, folder)
        result["paraview"] = check_export(folder)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="Use configured remote model for solver review")
    args = parser.parse_args()
    (ROOT / "out").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case114_", dir=ROOT / "out"))
    print(f"Artifacts: {work}", flush=True)
    try:
        result = asyncio.run(llm_experiment(work)) if args.llm else verify(work)
        save(work / "verification.json", result)
        if not args.llm and result["passed"]:
            for suffix in ("mesh", "gf"):
                shutil.copy2(work / "reference_fine" / f"ref.{suffix}", CASE / f"ref.{suffix}")
            print("Validated reference pair installed in case/case114.")
        print(f"Report: {work / 'verification.json'}")
        if args.llm:
            print(f"LLM result: {result['status']} ({result['reason']})")
            return 0 if result["status"] == "accepted" and result.get("field_error", {}).get("passed") else 1
        for name, passed in result["checks"].items():
            print(f"{'PASS' if passed else 'FAIL'} {name}")
        return 0 if result["passed"] else 1
    except Exception as exc:
        save(work / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
