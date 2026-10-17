"""Run the real Agent-MFEM accuracy loop and preserve every solve of case111.

Default: natural-language parsing and accuracy decisions use the configured
ECNU model. --dsl isolates the post-solve decision; --offline only measures the
initial DSL without a model. --evaluate RUN only rechecks saved outputs.
No scripted patch or reference field is fed to LLM.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy, assess, constrain_policy
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.node import FnNode
from agent_mfem.flow.pipeline import build_flow
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp
from display.mfem_paraview_viewer import discover_frames, read_frame, scalar_values
from scripts.verify_electronics_cases import compare, run, sample_points

EXAMPLE = ROOT / "examples/steady_heat_finned_sink_adaptive_3d.json"
CASE = ROOT / "case/case111"


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def initial_dsl() -> HeatDSL:
    raw = json.loads(EXAMPLE.read_text())
    raw["domain"]["mesh"]["geo_file"] = str(ROOT / raw["domain"]["mesh"]["geo_file"])
    return HeatDSL.from_dict(raw)


def check_problem(dsl: HeatDSL) -> bool:
    """Check parsed physics against authored input, independently of LLM checks."""
    expected = initial_dsl()
    domain = dsl.domain.model_dump()
    wanted = expected.domain.model_dump()
    mesh = domain.pop("mesh")
    wanted_mesh = wanted.pop("mesh")
    return (dsl.problem == expected.problem and dsl.physics == expected.physics
            and domain == wanted and dsl.output.name == "case111"
            and all(mesh[k] == wanted_mesh[k] for k in ("element", "backend", "geometry"))
            and Path(mesh["geo_file"]).resolve() == Path(wanted_mesh["geo_file"]).resolve())


def check_ascii(pvd: Path, field: Path) -> dict:
    frames = discover_frames(pvd)
    if len(frames) != 1:
        raise ValueError(f"Expected one steady frame: {pvd}")
    arrays = 0
    for vtu in pvd.parent.rglob("*.vtu"):
        data = list(ET.parse(vtu).iter("DataArray"))
        if not data or any(a.get("format", "ascii").lower() != "ascii" for a in data):
            raise ValueError(f"Non-ASCII or empty VTU: {vtu}")
        arrays += len(data)
    if not arrays:
        raise ValueError(f"No VTU arrays found: {pvd}")
    frame = read_frame(frames[0])  # Also resolves PVD -> PVTU -> VTU dependencies.
    values, association = scalar_values(frame, "temperature")
    import numpy as np
    if association != "point" or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Invalid temperature export: {pvd}")
    indices = sorted({i * (len(values) - 1) // 36 for i in range(37)})
    samples = probe_field(field.with_suffix(".mesh"), field, frame.points[indices].tolist())
    if any(t is None or not np.isfinite(t) for t in samples):
        raise ValueError(f"Missing GF samples for exported temperatures: {pvd}")
    error = max(abs(t - float(values[i])) for i, t in zip(indices, samples))
    # Existing VTU uses six significant ASCII digits, about 1e-4 K at 87 C.
    if error > 1e-4:
        raise ValueError(f"PVD/GF temperature mismatch: {error} K")
    return {"ascii_arrays": arrays, "temperature_points": len(values),
            "checked_points": len(indices), "max_GF_difference_K": error}


async def execute(work: Path, *, offline: bool, from_dsl: bool, policy: AccuracyPolicy) -> dict:
    intent = (CASE / "prompt.txt").read_text().replace(
        "case/case111/geometry.geo", str(CASE / "geometry.geo"))
    policy = constrain_policy(policy, intent)
    if not policy.allow_mesh_refinement or not policy.allow_order_increase:
        raise ValueError("case111 must allow both h refinement and p increase")
    candidate = work / "candidate"
    candidate.mkdir()
    rounds = []
    flow = build_flow(with_parse=not (from_dsl or offline))
    original_run = flow.nodes["run"]

    async def record_solve(state):
        state = await original_run.run(state)  # Unmodified real pipeline/runner.
        index = len(rounds)
        folder = work / "iterations" / f"solve_{index:02d}"
        shutil.copytree(candidate, folder)
        shutil.copyfile(CASE / "geometry.geo", folder / "geometry.geo")
        rep, dsl = state["report"], state["dsl"]
        save(folder / "dsl.json", dsl.normalized())
        save(folder / "run_report.json", asdict(rep))
        (folder / "stdout.log").write_text(rep.stdout)
        (folder / "stderr.log").write_text(rep.stderr)
        a = assess(dsl, rep.diag, policy)
        row = {"iteration": index, "directory": str(folder.relative_to(work)),
               "order": dsl.numerics.fem.order, "refine": dsl.domain.mesh.refine,
               "seconds": state["last_run_seconds"], "solver_ok": rep.ok,
               "diag": rep.diag, "accuracy": a.as_dict(),
               "prescribed_problem_preserved": check_problem(dsl)}
        rounds.append(row)
        save(work / "iterations.json", rounds)
        print(json.dumps({"iteration": index, "order": row["order"],
                          "refine": row["refine"], "ndofs": (rep.diag or {}).get("ndofs"),
                          "ZZ": a.relative_indicator, "status": a.status}), flush=True)
        return state

    flow.nodes["run"] = FnNode("run", record_solve)
    started = time.monotonic()
    with RunLogger(path=work / "llm") as logger:
        llm = None if offline else LLMClient(
            logger=logger, temperature=None, extra_body={"thinking": {"type": "disabled"}})
        source_files = [CASE / "prompt.txt", CASE / "geometry.geo", EXAMPLE, Path(__file__),
                        ROOT / "agent_mfem/accuracy.py", ROOT / "agent_mfem/flow/pipeline.py",
                        ROOT / "agent_mfem/dsl/render.py", ROOT / "agent_mfem/agent/dsl_fixer.py",
                        ROOT / "agent_mfem/agent/intent_parser.py", ROOT / "agent_mfem/runner.py"]
        save(work / "protocol.json", {
            "case": 111, "entry": "dsl" if from_dsl or offline else "natural_language",
            "offline": offline, "policy": policy.model_dump(),
            "model_alias": llm.model if llm else None,
            "base_url": llm._base_url if llm else None,
            "temperature": None, "thinking": "disabled" if llm else None,
            "reference_visible_to_llm": False,
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in source_files},
        })
        state = {"dsl": initial_dsl(), "intent": intent, "llm": llm, "workdir": candidate,
                 "include_state_snapshot": True, "ask_user": lambda _: intent,
                 "ask_confirm": lambda *_: True, "ask_sanity_confirm": lambda *_: True,
                 "max_attempts": 2, "name": "solver", "timeout": 300,
                 "llm_diagnose": False, "enable_sanity": True, "max_sanity_attempts": 3,
                 "repair_policy": "full", "dump_solution": True,
                 "accuracy_policy": policy, "attempts": 0, "trace": [], "dsl_history": []}
        try:
            state = await flow.run(state)
        except Exception as exc:
            save(work / "failure.json", {"type": type(exc).__name__, "error": str(exc),
                                         "usage": logger.summary()})
            raise
        usage = logger.summary()
    save(work / "trace.json", state["trace"])
    save(work / "final_dsl.json", state["dsl"].normalized())
    summary = {"case": 111, "status": state["status"], "halt_reason": state.get("halt_reason"),
               "agent_seconds": time.monotonic() - started,
               "accuracy_attempts": state.get("accuracy_attempts", 0),
               "accuracy": state["accuracy"].as_dict() if state.get("accuracy") else None,
               "usage": usage, "rounds": rounds,
               "accuracy_history": state.get("accuracy_history", [])}
    save(work / "result.json", summary)  # Persist model results before offline evaluation.
    return summary


def evaluate(work: Path, result: dict) -> None:
    """Post-hoc reference and fixed-physics checks; never influence the agent."""
    reference = ROOT / "case/case110/ref.gf"
    if not reference.exists():
        raise FileNotFoundError("Run scripts/verify_electronics_cases.py --save-reference first")
    result["evaluation_source_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), ROOT / "tools/electronics_reference.cpp",
                  ROOT / "tools/probe_field.cpp"]}
    # Build in the run directory so independent runs never race on one binary.
    cpp = work / "audit.cpp"
    cpp.write_text('#define ELECTRONICS_CASE 110\n#include "'
                   + str(ROOT / "tools/electronics_reference.cpp") + '"\n')
    ok, log, binary = compile_cpp(cpp)
    (work / "audit_compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    pvd_folder = work / "pvd"
    pvd_folder.mkdir(exist_ok=True)
    collection = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    datasets = ET.SubElement(collection, "Collection")
    for row in result["rounds"]:
        for key in ("evaluation_error", "heat_audit", "reference_error", "pvd_check", "pvd"):
            row.pop(key, None)
        folder = work / row["directory"]
        if not row["solver_ok"]:
            row["evaluation_error"] = "No completed solve; do not score a stale field"
            continue
        # Preserve failed/old audits when re-evaluating existing solver outputs.
        audit_dir = Path(tempfile.mkdtemp(prefix="audit_", dir=folder))
        row["audit_directory"] = str(audit_dir.relative_to(work))
        field = folder / "case111.gf"
        try:
            run([binary, "-m", field.with_suffix(".mesh"), "-g", field], audit_dir, audit_dir / "run.log")
            row["heat_audit"] = json.loads((audit_dir / "audit.json").read_text())
            row["reference_error"] = compare(110, sample_points(110, [.05, .04, .018]), reference, field)
            pvd = folder / "case111/case111.pvd"
            row["pvd_check"] = check_ascii(pvd, field)
            row["pvd"] = str(pvd.relative_to(work))
            for dataset in ET.parse(pvd).iter("DataSet"):
                linked = pvd.parent / dataset.attrib["file"]
                ET.SubElement(datasets, "DataSet", timestep=str(row["iteration"]), group="", part="0",
                              file=os.path.relpath(linked, pvd_folder))
        except (RuntimeError, ValueError, OSError) as exc:
            row["evaluation_error"] = str(exc)
    ET.ElementTree(collection).write(pvd_folder / "case111_adaptation.pvd", encoding="utf-8", xml_declaration=True)
    (pvd_folder / "README.txt").write_text(
        "PVD timestep is an adaptation iteration, NOT physical time.\n"
        "Keep this entire run directory: the PVD references ../iterations/.\n")
    rows = result["rounds"]
    result["checks"] = {
        "initial_P1_unrefined": bool(rows) and rows[0]["order"] == 1 and rows[0]["refine"] == 0,
        "initial_indicator_exceeds_target": bool(rows) and rows[0]["accuracy"]["status"] == "needs_refinement",
        "llm_proposed_and_reran": result["accuracy_attempts"] > 0 and len(rows) > 1,
        "actual_mesh_refinement": any(r["refine"] > 0 for r in rows),
        "all_solved_and_audited": bool(rows) and all(r["solver_ok"] and "evaluation_error" not in r
                                                    and r["prescribed_problem_preserved"] for r in rows),
        "final_ZZ_satisfied": result["status"] == "done" and (result["accuracy"] or {}).get("status") == "satisfied",
    }
    result["reference"] = {"case": 110, "scope": "Same physics, frozen numerical P2 reference; not analytic truth",
                           "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (reference, reference.with_suffix(".mesh"))}}
    save(work / "result.json", result)
    save(work / "iterations.json", rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsl", action="store_true", help="Start with authored DSL; LLM still chooses accuracy actions")
    parser.add_argument("--offline", action="store_true", help="Initial DSL solve only; zero API calls")
    parser.add_argument("--evaluate", type=Path, metavar="RUN", help="Re-audit a saved run; zero model/solver calls")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.evaluate:
        work = args.evaluate.resolve()
        saved = work / "result.json"
        backup = work / f"result_before_reaudit_{time.time_ns()}.json"
        shutil.copyfile(saved, backup)
        result = json.loads(saved.read_text())
        result["previous_evaluation"] = backup.name
        evaluate(work, result)
        print(json.dumps({"status": result["status"], "halt_reason": result["halt_reason"],
                          "checks": result["checks"]}, ensure_ascii=False, indent=2))
        return 0 if result["checks"]["all_solved_and_audited"] else 1
    (ROOT / "out").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case111_adaptive_", dir=ROOT / "out"))
    print(f"Results: {work}", flush=True)
    policy = AccuracyPolicy(mode="report" if args.offline else "adaptive",
                            relative_target=.02, max_attempts=5, max_order=4, max_dofs=400_000)
    result = asyncio.run(execute(work, offline=args.offline, from_dsl=args.dsl, policy=policy))
    evaluate(work, result)
    print(json.dumps({"status": result["status"], "halt_reason": result["halt_reason"],
                      "checks": result["checks"], "usage": result["usage"]}, ensure_ascii=False, indent=2))
    keys = ("initial_P1_unrefined", "initial_indicator_exceeds_target", "all_solved_and_audited")
    if not args.offline:
        keys += ("llm_proposed_and_reran", "final_ZZ_satisfied")
    return 0 if all(result["checks"][key] for key in keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
