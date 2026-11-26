"""Verify case101 without LLM calls: geometry, slit masking, energy and convergence.

Run from the repository root: venv/bin/python scripts/verify_case101.py
Budgets are predeclared engineering regression limits, not NL success thresholds.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL  # noqa: E402
from agent_mfem.dsl.mesh_build import gmsh_bin  # noqa: E402
from agent_mfem.probe import probe_field  # noqa: E402
from agent_mfem.runner import compile_cpp, is_built, mfem_dir, probe_dsl  # noqa: E402
from scripts.compare_fields import score  # noqa: E402

CASE = ROOT / "case" / "case101"
EXAMPLE = ROOT / "examples" / "transient_heat_slit_multi_through_holes_3d.json"
BUDGETS = {"space": 0.01, "time": 0.01, "space_time": 0.02, "dsl": 0.05}
# Independent SI contract; do not derive the oracle from the candidate DSL.
HOLES = ((0.04, 0.06, 0.02, 0.05), (0.09, 0.11, 0.055, 0.085),
         (0.14, 0.16, 0.025, 0.055))
CAPACITY = 7850 * 460 * 0.000364


def window_integral(a: float, b: float, center: float, width: float) -> float:
    """Exact integral of the tanh window; stable even far outside the slit."""
    eps = 0.005

    def logcosh(x):
        return abs(x) + math.log1p(math.exp(-2 * abs(x))) - math.log(2)

    def primitive(x):
        return eps / 2 * (logcosh((x-center+width/2)/eps)
                          - logcosh((x-center-width/2)/eps))

    return primitive(b) - primitive(a)


def exact_power(t: float, *, perforated: bool = True) -> float:
    """Spatially exact incoming power, NOT q0*length*width over fictitious caps."""
    if not 0 <= t <= 8:
        return 0.0

    def rectangle(x0, x1, y0, y1):
        return (window_integral(x0, x1, 0.02 + 0.02*t, 0.015)
                * window_integral(y0, y1, 0.05, 0.08))

    area = rectangle(0, 0.2, 0, 0.1)
    if perforated:
        area -= sum(rectangle(*hole) for hole in HOLES)
    return 100000 * area


def check_history(path: Path, dt: float) -> dict:
    """Check all time steps, including the source-off insulated relaxation."""
    with path.open() as handle:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]
    if len(rows) != round(10 / dt) + 1 or any(
        not math.isfinite(value) for row in rows for value in row.values()
    ):
        raise RuntimeError(f"Invalid/nonfinite history: {path}")
    exact_energy = 0.0
    worst_power = worst_balance = 0.0
    for i, row in enumerate(rows):
        t = i * dt
        if abs(row["time_s"] - t) > 1e-9:
            raise RuntimeError("History does not match the requested time grid")
        if i == 0:
            if abs(row["mean_temperature_C"] - 20) > 1e-10:
                raise RuntimeError("Initial temperature is not 20 C")
            continue
        power = exact_power(t)
        exact_energy += dt * power  # Same right-endpoint BE time quadrature.
        worst_power = max(worst_power, abs(row["power_W"] - power) / 120)
        for field in ("stored_energy_J", "injected_energy_J"):
            worst_balance = max(worst_balance,
                                abs(row[field] - exact_energy) / max(exact_energy, 1))
        if abs(row["mean_temperature_C"] - 20 - row["stored_energy_J"] / CAPACITY) > 1e-9:
            raise RuntimeError("Mean temperature and stored energy disagree")
    off = [row for row in rows if row["time_s"] >= 8 - 1e-9]
    mean_drift = max(abs(row["mean_temperature_C"] - off[0]["mean_temperature_C"])
                     for row in off)
    dissipates = (off[-1]["variance_K2"] < off[0]["variance_K2"] and
                  all(b["variance_K2"] <= a["variance_K2"] + 1e-10
                      for a, b in zip(off, off[1:])))
    if (worst_power > 1e-4 or worst_balance > 1e-5 or mean_drift > 1e-8
            or not dissipates or any(row["power_W"] != 0 for row in off[1:])):
        raise RuntimeError(f"Slit/energy oracle failed: power={worst_power}, "
                           f"energy={worst_balance}, off_mean_drift={mean_drift}")
    return {"max_power_error_over_120W": worst_power,
            "max_energy_error_vs_exact_BE": worst_balance,
            "absorbed_energy_J": exact_energy,
            "final_mean_temperature_C": rows[-1]["mean_temperature_C"],
            "source_off_mean_drift_K": mean_drift,
            "source_off_variance_decreases": dissipates}


def _run(command: list[str], cwd: Path) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600)
    output = result.stdout + result.stderr
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}: {' '.join(command)}\n{output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=ROOT / "out" / "case101")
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

    print("Building independent case101 reference: P2, h=0.005 m, dt=0.025 s...", flush=True)
    _run([gmsh_bin(), str(CASE / "holes.geo"), "-3", "-format", "msh22", "-v", "2",
          "-o", str(base / "holes.msh")], base)
    ok, log, binary = compile_cpp(CASE / "reference.cpp")
    if not ok:
        raise RuntimeError(log)
    print(_run([str(binary), "-vis", "1"], base), end="", flush=True)
    histories = {"base": check_history(base / "history.csv", 0.025)}

    space, time, fine = (work / name for name in
                         ("space_refined", "time_refined", "space_time_refined"))
    for path in (space, time, fine):
        path.mkdir(exist_ok=True)
    _run([gmsh_bin(), str(CASE / "holes.geo"), "-3", "-format", "msh22", "-v", "2",
          "-clscale", "0.7", "-o", str(space / "holes.msh")], space)
    comparisons = {}
    for label, path, mesh, dt in [
        ("space", space, space / "holes.msh", 0.025),
        ("time", time, base / "holes.msh", 0.0125),
        ("space_time", fine, space / "holes.msh", 0.0125),
    ]:
        print(f"Checking {label} refinement, dt={dt} s...", flush=True)
        print(_run([str(binary), "-m", str(mesh), "-dt", str(dt)], path), end="", flush=True)
        histories[label] = check_history(path / "history.csv", dt)
        comparisons[label] = score(path / "ref.gf", base / "ref.gf", args.probe)

    def run_candidate(candidate_raw, path):
        # The executable must not occupy the ParaView output directory's name.
        report = probe_dsl(HeatDSL.from_dict(candidate_raw), path, name="solver",
                           dump_solution=True, timeout=600)
        if not report.ok or not report.diag["converged"] or report.diag["nonfinite_nodes"]:
            raise RuntimeError(report.compile_log or report.stderr or report.stdout)
        return report

    print("Checking DSL -> OCC -> Gmsh -> MFEM: P1, h~0.00333 m, dt=0.1 s...", flush=True)
    candidate = work / "dsl"
    report = run_candidate(raw, candidate)
    pvd = candidate / "case101" / "case101.pvd"
    frames = ET.parse(pvd).getroot().findall(".//DataSet")
    if ([float(frame.attrib["timestep"]) for frame in frames] != [i * 0.5 for i in range(21)]
            or any(not (pvd.parent / frame.attrib["file"]).is_file() for frame in frames)):
        raise RuntimeError("Expected 21 saved frames from 0 to 10 s, every 0.5 s")
    print(_run([str(binary), "-m", str(candidate / "holes.msh"), "-check", "1"], work), end="")
    candidate_error = score(fine / "ref.gf", candidate / "case101.gf", args.probe)
    centers = [[(v.min[0]+v.max[0])/2, (v.min[1]+v.max[1])/2, z]
               for v in dsl.domain.voids for z in (0, 0.005, 0.01, 0.015, 0.02)]
    thickness_deltas = {}
    for label, gf in (("reference", fine / "ref.gf"), ("dsl", candidate / "case101.gf")):
        if any(value is not None for value in probe_field(gf.with_suffix(".mesh"), gf, centers)):
            raise RuntimeError(f"Hole or opening contains field values: {gf}")
        bottom, top = probe_field(gf.with_suffix(".mesh"), gf,
                                  [[0.18, 0.05, 0], [0.18, 0.05, 0.02]])
        if bottom is None or top is None or top - bottom <= 0.1:
            raise RuntimeError("Missing positive through-thickness heating gradient")
        thickness_deltas[label] = top - bottom

    # A stationary slit can conserve energy too. It must fail the field oracle.
    print("Negative control: stationary slit instead of the requested scan...", flush=True)
    wrong = copy.deepcopy(raw)
    wrong["physics"]["surface_sources"][0]["velocity"] = [0, 0]
    wrong["output"]["save_every"] = 100
    negative = work / "stationary_slit"
    run_candidate(wrong, negative)
    negative_error = score(fine / "ref.gf", negative / "case101.gf", args.probe)
    rejected = negative_error.rel_max > BUDGETS["dsl"]
    passed = (all(result.rel_max <= BUDGETS[label] for label, result in comparisons.items())
              and candidate_error.rel_max <= BUDGETS["dsl"] and rejected)
    summary = {
        "reference": str(fine / "ref.gf"), "geometry": "three_z_through_holes",
        "t_end": 10, "source_active_time": [0, 8], "base_reference_dt": 0.025, "reference_dt": 0.0125,
        "candidate_dt": 0.1, "probe_per_axis": args.probe,
        "refinement": {label: asdict(result) for label, result in comparisons.items()},
        "dsl_vs_refined_reference": asdict(candidate_error), "budgets": BUDGETS,
        "energy_oracles": histories, "hole_centers_and_openings_empty": True,
        "top_minus_bottom_K_at_x018_y005": thickness_deltas,
        "candidate_temperature_range_C": [report.diag["T_min"], report.diag["T_max"]],
        "candidate_saved_frames": len(frames),
        "stationary_slit_negative": {"score": asdict(negative_error), "rejected": rejected},
        "passed": passed,
    }
    (work / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    for label, result in comparisons.items():
        print(f"Reference {label} refinement: RMS {result.rel_rms:.4%}, Max {result.rel_max:.4%}")
    print(f"DSL vs refined reference: RMS {candidate_error.rel_rms:.4%}, Max {candidate_error.rel_max:.4%}")
    print(f"Stationary slit negative: Max {negative_error.rel_max:.4%}; rejected={rejected}")
    print(f"Verification summary: {work / 'verification.json'}")
    print("case101 verification " + ("PASSED" if passed else "FAILED"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
