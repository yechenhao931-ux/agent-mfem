"""Build case8 reference levels in the work directory and verify the DSL path without an LLM.

    venv/bin/python scripts/verify_case8.py

Numerical checks are regression budgets, not calibrated NL error thresholds.
"""
from __future__ import annotations

import argparse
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
from agent_mfem.runner import compile_cpp, is_built, mfem_dir, probe_dsl  # noqa: E402
from scripts.compare_fields import score  # noqa: E402

CASE = ROOT / "case" / "case8"


def _run(command: list[str], cwd: Path, *, expected_exit: int = 0) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=120)
    output = result.stdout + result.stderr
    if result.returncode != expected_exit:
        raise RuntimeError(f"Command exited {result.returncode}: {' '.join(command)}\n{output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=ROOT / "out" / "case8_through_hole")
    parser.add_argument("--probe", type=int, default=25, help="Odd samples per axis (>= 3)")
    args = parser.parse_args()
    if args.probe < 3 or args.probe % 2 == 0:
        parser.error("--probe must be odd and >= 3")
    if not is_built(mfem_dir()):
        parser.error(f"MFEM is not built at {mfem_dir()}")
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    base = work / "base_reference"
    base.mkdir(exist_ok=True)

    print("Building independent case8 reference (perforated surfaces, z-through hole, P2)...", flush=True)
    _run([gmsh_bin(), str(CASE / "cavity.geo"), "-3", "-format", "msh22", "-v", "2",
          "-o", str(base / "cavity.msh")], base)
    ok, log, binary = compile_cpp(CASE / "reference.cpp")
    if not ok:
        raise RuntimeError(log)
    print(_run([str(binary)], base), end="", flush=True)

    print("Checking a finer reference (mesh-size factor 0.7)...", flush=True)
    fine = work / "refined_reference"
    fine.mkdir(exist_ok=True)
    _run([gmsh_bin(), str(CASE / "cavity.geo"), "-3", "-format", "msh22", "-v", "2",
          "-clscale", "0.7", "-o", str(fine / "cavity.msh")], fine)
    print(_run([str(binary), "-m", str(fine / "cavity.msh")], fine), end="", flush=True)
    reference_delta = score(fine, base, args.probe)

    print("Checking DSL -> OpenCASCADE -> Gmsh -> MFEM (P1)...", flush=True)
    raw = json.loads((ROOT / "examples" / "steady_heat_box_through_hole_3d.json").read_text())
    dsl = HeatDSL.from_dict(raw)
    candidate = work / "dsl"
    report = probe_dsl(dsl, candidate, name="case8", dump_solution=True, timeout=120)
    if not report.ok or not report.diag["converged"] or report.diag["nonfinite_nodes"]:
        raise RuntimeError(report.compile_log or report.stderr or report.stdout)
    mesh_file = candidate / Path(dsl.domain.mesh.msh_file).name
    # Exact volume/boundary checks supplement score()'s sampled geometry guard.
    print(_run([str(binary), "-m", str(mesh_file), "-check", "1"], candidate), end="")
    candidate_error = score(fine, candidate / f"{dsl.output.name}.gf", args.probe)

    print("Negative control: omitting the cavity must fail geometry validation...", flush=True)
    wrong = dsl.normalized()
    wrong["domain"]["voids"] = []
    wrong_mesh = build_mesh(HeatDSL.from_dict(wrong), work / "missing_cavity")
    _run([str(binary), "-m", str(wrong_mesh), "-check", "1"], work, expected_exit=2)

    print("Negative control: a closed cavity must not pass as a through hole...", flush=True)
    closed = json.loads((ROOT / "examples" / "steady_heat_box_void_3d.json").read_text())
    closed_mesh = build_mesh(HeatDSL.from_dict(closed), work / "closed_cavity")
    _run([str(binary), "-m", str(closed_mesh), "-check", "1"], work, expected_exit=2)

    passed = (reference_delta.missed == 0 and candidate_error.missed == 0 and
              reference_delta.rel_max <= 0.01 and candidate_error.rel_max <= 0.02)
    summary = {"reference": str(fine / "ref.gf"), "probe_per_axis": args.probe,
               "reference_refinement": asdict(reference_delta),
               "dsl_vs_refined_reference": asdict(candidate_error),
               "geometry": "z_through_hole", "missing_cavity_rejected": True,
               "closed_cavity_rejected": True, "passed": passed}
    (work / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Reference refinement: RMS {reference_delta.rel_rms:.4%}, Max {reference_delta.rel_max:.4%}")
    print(f"DSL vs refined reference: RMS {candidate_error.rel_rms:.4%}, Max {candidate_error.rel_max:.4%}")
    print("Budgets: reference Max <= 1%, DSL Max <= 2% of reference sampled range.")
    print(f"Verification summary: {work / 'verification.json'}")
    print("case8 verification " + ("PASSED" if passed else "FAILED"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
