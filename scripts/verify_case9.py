"""Rebuild the case9 transient reference and verify geometry, mesh/time convergence.

Run from the repository root: venv/bin/python scripts/verify_case9.py
The budgets are engineering regression checks, not calibrated NL acceptance rates.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL, build_mesh  # noqa: E402
from agent_mfem.dsl.mesh_build import gmsh_bin  # noqa: E402
from agent_mfem.probe import probe_field  # noqa: E402
from agent_mfem.runner import compile_cpp, is_built, mfem_dir, probe_dsl  # noqa: E402
from scripts.compare_fields import score  # noqa: E402

CASE = ROOT / "case" / "case9"
EXAMPLE = ROOT / "examples" / "transient_heat_multi_through_holes_3d.json"


def _run(command: list[str], cwd: Path, expected_exit: int = 0) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600)
    output = result.stdout + result.stderr
    if result.returncode != expected_exit:
        raise RuntimeError(f"Command exited {result.returncode}: {' '.join(command)}\n{output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=ROOT / "out" / "case9")
    parser.add_argument("--probe", type=int, default=25, help="Odd probe count per axis, >=3")
    args = parser.parse_args()
    if args.probe < 3 or args.probe % 2 == 0:
        parser.error("--probe must be odd and >=3")
    if not is_built(mfem_dir()):
        parser.error("MFEM must be built before verification")
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    base = work / "base_reference"
    base.mkdir(exist_ok=True)
    raw = json.loads(EXAMPLE.read_text())
    dsl = HeatDSL.from_dict(raw)

    print("Building case9 reference: independent geometry, P2, h=0.005 m, dt=0.5 s...", flush=True)
    _run([gmsh_bin(), str(CASE / "holes.geo"), "-3", "-format", "msh22", "-v", "2",
          "-o", str(base / "holes.msh")], base)
    ok, log, binary = compile_cpp(CASE / "reference.cpp")
    if not ok:
        raise RuntimeError(log)
    print(_run([str(binary), "-vis", "1"], base), end="", flush=True)

    # Vary only one discretization at a time to distinguish spatial/time error.
    space = work / "space_refined"
    time = work / "time_refined"
    fine = work / "space_time_refined"
    for path in (space, time, fine):
        path.mkdir(exist_ok=True)
    _run([gmsh_bin(), str(CASE / "holes.geo"), "-3", "-format", "msh22", "-v", "2",
          "-clscale", "0.7", "-o", str(space / "holes.msh")], space)
    comparisons = {}
    for label, path, mesh, dt in [
        ("space", space, space / "holes.msh", "0.5"),
        ("time", time, base / "holes.msh", "0.25"),
        ("space_time", fine, space / "holes.msh", "0.25"),
    ]:
        print(f"Checking {label} refinement, dt={dt} s...", flush=True)
        print(_run([str(binary), "-m", str(mesh), "-dt", dt], path), end="", flush=True)
        comparisons[label] = score(path / "ref.gf", base / "ref.gf", args.probe)

    print("Checking DSL -> OCC -> Gmsh -> transient MFEM, P1, dt=1 s...", flush=True)
    candidate = work / "dsl"
    report = probe_dsl(dsl, candidate, name="case9", dump_solution=True, timeout=600)
    if not report.ok or not report.diag["converged"] or report.diag["nonfinite_nodes"]:
        raise RuntimeError(report.compile_log or report.stderr or report.stdout)
    print(_run([str(binary), "-m", str(candidate / "holes.msh"), "-check", "1"], work), end="")
    candidate_error = score(fine / "ref.gf", candidate / "case9.gf", args.probe)

    centers = [[(v.min[0]+v.max[0])/2, (v.min[1]+v.max[1])/2, z]
               for v in dsl.domain.voids for z in (0, 0.005, 0.01, 0.015, 0.02)]
    for gf in (base / "ref.gf", candidate / "case9.gf"):
        if any(value is not None for value in probe_field(gf.with_suffix(".mesh"), gf, centers)):
            raise RuntimeError(f"Hole or opening contains field values in {gf}")

    print("Negative controls: missing hole, closed hole, shifted hole, wrong time...", flush=True)
    for label in ("missing_hole", "closed_hole", "shifted_hole"):
        wrong = copy.deepcopy(raw)
        if label == "missing_hole":
            wrong["domain"]["voids"].pop()
        elif label == "closed_hole":
            wrong["domain"]["voids"][1]["min"][2] = 0.005
            wrong["domain"]["voids"][1]["max"][2] = 0.015
        else:  # Same volume and hole area, wrong physical position.
            for key in ("min", "max"):
                wrong["domain"]["voids"][1][key][1] -= 0.01
        mesh = build_mesh(HeatDSL.from_dict(wrong), work / label)
        _run([str(binary), "-m", str(mesh), "-check", "1"], work, expected_exit=2)

    early = work / "early_time"
    early.mkdir(exist_ok=True)
    print(_run([str(binary), "-m", str(base / "holes.msh"), "-te", "100"], early), end="")
    try:
        score(base / "ref.gf", early / "ref.gf", args.probe)
    except ValueError as exc:
        if "瞬态终时不一致" not in str(exc):
            raise
    else:
        raise RuntimeError("A t=100 s field must not be scored against t=200 s")

    budgets = {"space": 0.01, "time": 0.005, "space_time": 0.015, "dsl": 0.03}
    passed = (all(result.rel_max <= budgets[label] for label, result in comparisons.items())
              and candidate_error.rel_max <= budgets["dsl"])
    summary = {
        "reference": str(fine / "ref.gf"), "geometry": "three_z_through_holes",
        "t_end": 200, "base_reference_dt": 0.5, "reference_dt": 0.25, "candidate_dt": 1, "probe_per_axis": args.probe,
        "refinement": {label: asdict(result) for label, result in comparisons.items()},
        "dsl_vs_refined_reference": asdict(candidate_error), "budgets": budgets,
        "hole_centers_and_openings_empty": True,
        "negative_controls_rejected": ["missing_hole", "closed_hole", "shifted_hole", "wrong_time"],
        "passed": passed,
    }
    (work / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    for label, result in comparisons.items():
        print(f"Reference {label} refinement: RMS {result.rel_rms:.4%}, Max {result.rel_max:.4%}")
    print(f"DSL vs refined reference: RMS {candidate_error.rel_rms:.4%}, Max {candidate_error.rel_max:.4%}")
    print(f"Verification summary: {work / 'verification.json'}")
    print("case9 verification " + ("PASSED" if passed else "FAILED"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
