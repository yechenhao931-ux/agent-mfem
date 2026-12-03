"""Build case120's reference and test its topology oracle, or audit real NL runs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL, build_mesh
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.compare_fields import score

CASE = ROOT / "case" / "case120"
EXAMPLE = ROOT / "examples" / "steady_heat_through_hole_and_cavity_3d.json"
PROBE = 17
REF_LIMIT = 0.01  # relative to sampled reference temperature range
FIELD_LIMIT = 0.02
REFERENCE_FILES = ("ref.mesh", "ref.gf", "ref.meta")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_mesh(binary, mesh):
    proc = subprocess.run([binary, "-m", mesh, "-check", "1"], text=True,
                          capture_output=True, timeout=180)
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"Mesh audit failed to execute: {proc.stderr or proc.stdout}")
    report = json.loads(proc.stdout)
    if report["pass"] != (proc.returncode == 0):
        raise ValueError("Inconsistent mesh audit report and exit code")
    return report


def prepare(work, binary):
    for level, scale in (("base", "1"), ("fine", "0.7")):
        folder = work / level
        folder.mkdir()
        mesh = folder / "reference.msh"
        subprocess.run([gmsh_bin(), str(CASE / "reference.geo"), "-3", "-clscale", scale,
                        "-format", "msh22", "-v", "2", "-o", str(mesh)], check=True, timeout=180)
        subprocess.run([binary, "-m", mesh, "-o", "2"], cwd=folder, check=True, timeout=300)

    fine = work / "fine"
    reference_check = score(fine, work / "base", PROBE)
    raw = json.loads(EXAMPLE.read_text())
    dsl = HeatDSL.model_validate(raw)
    candidate = work / "fixed_dsl"
    result = probe_dsl(dsl, candidate, dump_solution=True, timeout=180)
    if not result.ok or not result.diag["converged"] or result.diag["nonfinite_nodes"]:
        raise RuntimeError(result.compile_log or result.stderr or result.stdout)
    field = candidate / (dsl.output.name + ".gf")
    positive = audit_mesh(binary, field.with_suffix(".mesh"))
    field_check = score(fine, field, PROBE)

    controls = {}
    for label, z_intervals in {
        "swapped": [(0.004, 0.016), (0, 0.020)],
        "both_through": [(0, 0.020), (0, 0.020)],
        "missing_cavity": [(0, 0.020)],
    }.items():
        wrong = dsl.normalized()
        wrong["domain"]["voids"] = wrong["domain"]["voids"][:len(z_intervals)]
        for void, (lo, hi) in zip(wrong["domain"]["voids"], z_intervals):
            void["min"][2], void["max"][2] = lo, hi
        wrong_mesh = build_mesh(HeatDSL.model_validate(wrong), work / label)
        controls[label] = audit_mesh(binary, wrong_mesh)
    equal_volume = math.isclose(positive["solid_volume_m3"], controls["swapped"]["solid_volume_m3"],
                                rel_tol=1e-7)
    passed = (positive["pass"] and all(not c["pass"] for c in controls.values())
              and equal_volume and reference_check.rel_max <= REF_LIMIT
              and field_check.rel_max <= FIELD_LIMIT)
    report = {"passed": passed, "llm_calls": 0, "probe_per_axis": PROBE,
              "reference_refinement": {**asdict(reference_check), "rel_max": reference_check.rel_max,
                                       "relative_limit": REF_LIMIT},
              "fixed_dsl_field": {**asdict(field_check), "rel_max": field_check.rel_max,
                                  "relative_limit": FIELD_LIMIT},
              "fixed_dsl_geometry": positive, "negative_controls": controls,
              "swapped_preserves_volume": equal_volume,
              "reference_sha256": {name: digest(fine / name) for name in REFERENCE_FILES}}
    save(work / "verification.json", report)
    if not passed:
        raise ValueError(f"Reference or control validation failed: {work / 'verification.json'}")
    for name in REFERENCE_FILES:
        shutil.copyfile(fine / name, CASE / name)
    save(CASE / "reference.json", {
        "case": "case120", "problem": "steady_heat",
        "method": "Independent MFEM H1 P2 solve on hand-built Gmsh geometry",
        "mesh_size_m": {"base": 0.004, "exported": 0.0028},
        "prompt_sha256": digest(CASE / "prompt.txt"),
        "source_sha256": {name: digest(CASE / name) for name in
                          ("reference.geo", "reference.cpp", "mesh_audit.hpp")},
        "files_sha256": report["reference_sha256"],
        "refinement_check": {"probe_per_axis": PROBE, "located": reference_check.located,
                             "rms_K": reference_check.rms, "max_K": reference_check.max,
                             "relative_max": reference_check.rel_max, "relative_limit": REF_LIMIT},
        "rebuild_command": "venv/bin/python scripts/verify_case120.py",
    })
    print(f"Reference and controls passed. Report: {work / 'verification.json'}", flush=True)


def inspect_dsl(path):
    if not path.is_file():
        return {"status": "missing"}
    domain = json.loads(path.read_text())["domain"]
    if domain["mesh"]["geometry"] == "file":
        return {"status": "external_geometry", "sha256": digest(path)}
    # Compare geometry in metres, independently of labels, void order or meshing choices.
    expected = [
        (0.018, 0.020, 0, 0.034, 0.032, 0.020),
        (0.078, 0.044, 0.004, 0.094, 0.056, 0.016),
    ]
    boxes = sorted(v["min"] + v["max"] for v in domain.get("voids", []))

    def matches(actual, target):
        return len(actual) == len(target) and all(
            math.isclose(a, b, rel_tol=0, abs_tol=1e-9) for a, b in zip(actual, target))

    correct = (domain["dim"] == 3 and domain["shape"] == "box"
               and matches(domain["origin"], (0, 0, 0)) and matches(domain["size"], (.12, .08, .02))
               and len(boxes) == len(expected) and all(matches(a, b) for a, b in zip(boxes, expected)))
    return {"status": "pass" if correct else "fail", "void_boxes_m": boxes, "sha256": digest(path)}


def audit_run(binary, run):
    parsed = inspect_dsl(run / "parsed_dsl.json")
    final = inspect_dsl(run / "healed.json")
    # A Gmsh input can explain a failed solve, even if the solver never exported a field.
    # Keep it distinct from the native mesh saved after refinement.
    pairs = [p for p in run.glob("*.mesh") if p.with_suffix(".gf").is_file()]
    report = {"parsed_dsl": parsed, "final_dsl": final, "mesh": None}
    status = "incomplete"
    if len(pairs) != 1:
        report["reason"] = f"Expected one delivered native mesh/GF pair, found {len(pairs)}"
    files = pairs if pairs else list(run.glob("*.msh"))
    if len(files) == 1:
        path = files[0]
        key = "mesh" if pairs else "gmsh_input"
        try:
            geometry = audit_mesh(binary, path)
            report[key] = {**geometry, "file": path.name, "sha256": digest(path)}
            if pairs:
                status = "pass" if geometry["pass"] else "fail"
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            report[key] = {"file": path.name, "error": str(exc)}
            status = "error" if pairs else "incomplete"
    report["geometry_status"] = status
    save(run / "topology.json", report)
    print(f"{run.name}: geometry={status}, parsed DSL={parsed['status']}, final DSL={final['status']}"
          f" ({run / 'topology.json'})", flush=True)
    return status == "pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent-runs", type=int, metavar="K",
                      help="run K real natural-language trials and then audit each delivered mesh")
    mode.add_argument("--audit-run", type=Path, metavar="RUN_DIR",
                      help="inspect an existing repeat_case runNN directory, without calling the model")
    args = parser.parse_args()
    if args.agent_runs is not None and args.agent_runs < 1:
        parser.error("--agent-runs needs a positive number")
    if args.audit_run and not args.audit_run.is_dir():
        parser.error("--audit-run must point to an existing runNN directory")
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case120_", dir=out))
    for source in ("reference.cpp", "mesh_audit.hpp"):
        shutil.copyfile(CASE / source, work / source)
    ok, log, binary = compile_cpp(work / "reference.cpp")
    if not ok:
        raise RuntimeError(log)
    if args.audit_run:
        return 0 if audit_run(binary, args.audit_run.resolve()) else 1
    manifest = CASE / "reference.json"
    if (args.agent_runs is None or not manifest.is_file()
            or not all((CASE / name).is_file() for name in REFERENCE_FILES)):
        prepare(work, binary)
    elif json.loads(manifest.read_text())["files_sha256"] != {
        name: digest(CASE / name) for name in REFERENCE_FILES
    }:
        parser.exit(1, "Reference checksum mismatch. Rebuild with scripts/verify_case120.py.\n")
    if args.agent_runs is None:
        return 0
    parent = ROOT / "workspace" / "repeat_case120"
    batch = parent / work.name
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/repeat_case.py"), str(CASE),
                    "-k", str(args.agent_runs), "--temperature", "1.0", "--accuracy-mode", "report",
                    "--run-timeout", "300", "--tol", str(FIELD_LIMIT), "--probe", str(PROBE),
                    "--output-dir", str(batch)], cwd=ROOT)
    results = [audit_run(binary, batch / f"run{i:02d}") for i in range(1, args.agent_runs + 1)
               if (batch / f"run{i:02d}").is_dir()]
    if proc.returncode:
        return proc.returncode
    return 0 if len(results) == args.agent_runs and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
