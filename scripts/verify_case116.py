"""Offline validation of ideal-step slab cooling; no LLM calls.

Compare MFEM at all six COMSOL dimensionless observation times against a
Fourier series, study time refinement, and install the verified reference GF.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.compare_fields import score

CASE = ROOT / "case/case116"
EXAMPLE = ROOT / "examples/transient_heat_slab_quench_2d.json"
TIMES = (1., 4., 10., 20., 40., 60.)
# Off-node x samples on three transverse lines; same physical points each run.
POINTS = [(.02*(i+.5)/161, y) for y in (.0003, .001, .0017) for i in range(161)]
FIELD_LIMIT_K = .5  # Fixed engineering regression budget, not a COMSOL claim.


def temperature(x: float, t: float, terms: int = 128) -> float:
    """Centered cosine series; C++ exporter uses the shifted sine form."""
    if t <= 0 or terms < 1:
        raise ValueError("Evaluate the series only at positive time with positive terms")
    eta, tau = (x-.01)/.01, 1e-6*t/.01**2
    theta = sum(4/math.pi * (-1)**n/(2*n+1)
                * math.cos((2*n+1)*math.pi*eta/2)
                * math.exp(-(2*n+1)**2*math.pi**2*tau/4) for n in range(terms))
    return 20 + 80*theta


def initial_dsl() -> HeatDSL:
    return HeatDSL.model_validate_json(EXAMPLE.read_text())


def save(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def values(folder: Path, stem: str):
    data = probe_field(folder/f"{stem}.mesh", folder/f"{stem}.gf", POINTS, timeout=60)
    if len(data) != len(POINTS) or any(v is None or not math.isfinite(v) for v in data):
        raise ValueError(f"Missing/nonfinite samples in {folder}")
    return np.asarray(data)


def error(sampled, t):
    exact = np.array([temperature(x, t) for x, _ in POINTS])
    difference = sampled-exact
    return {"max_K": float(np.max(np.abs(difference))),
            "rms_K": float(np.sqrt(np.mean(difference**2))),
            "max_relative_to_80K": float(np.max(np.abs(difference)))/80,
            "y_variation_K": float(np.max(np.ptp(sampled.reshape(3, 161), axis=0)))}


def export_check(folder: Path, required_times) -> bool:
    pvds = list(folder.rglob("*.pvd"))
    vtus = list(folder.rglob("*.vtu"))
    if len(pvds) != 1 or not vtus:
        return False
    datasets = list(ET.parse(pvds[0]).iter("DataSet"))
    times = [float(entry.get("timestep")) for entry in datasets]
    return (all(any(abs(t-s) < 1e-8 for s in times) for t in required_times)
            and all((pvds[0].parent/entry.get("file")).is_file() for entry in datasets)
            and all(all(a.get("format") == "ascii" for a in ET.parse(p).iter("DataArray"))
                    for p in vtus))


def verify(work: Path) -> dict:
    ref = work/"reference"
    ref.mkdir()
    shutil.copy2(CASE/"reference.cpp", ref/"reference.cpp")
    ok, log, binary = compile_cpp(ref/"reference.cpp")
    (ref/"compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    proc = subprocess.run([str(binary)], cwd=ref, capture_output=True, text=True, timeout=60)
    (ref/"stdout.log").write_text(proc.stdout)
    (ref/"stderr.log").write_text(proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    ref_error = error(values(ref, "ref"), 60.)
    rows, sampled = {}, {}
    configurations = [(f"t{t:g}", t, .02, 80) for t in TIMES]
    configurations += [("coarse_dt", 1., .2, 80), ("medium_dt", 1., .1, 80),
                       ("fine_mesh", 1., .02, 160)]
    for label, t, dt, nx in configurations:
        print(f"{label}: t={t:g} s, dt={dt:g} s, nx={nx}", flush=True)
        raw = initial_dsl().normalized()
        raw["numerics"]["time"].update(t_end=t, dt=dt)
        raw["domain"]["mesh"]["resolution"] = [nx, 4]
        raw["output"]["save_every"] = round(1/dt)
        dsl = HeatDSL.model_validate(raw)
        folder = work/label
        report = probe_dsl(dsl, folder, name="solve", dump_solution=True, timeout=120)
        save(folder/"dsl.json", dsl.normalized())
        save(folder/"run_report.json", asdict(report))
        if not report.ok:
            raise RuntimeError(f"{label}: see {folder / 'run_report.json'}")
        sampled[label] = values(folder, "case116")
        physical = phys_check(report.diag, dsl)
        row = {"t_s": t, "dt_s": dt, "nx": nx, "diag": report.diag,
               "physical": asdict(physical), "error": error(sampled[label], t),
               "ascii_series": export_check(folder, TIMES if t == 60 else [t])}
        rows[label] = row
        save(work/"attempts.json", rows)
        print(f"  Max={row['error']['max_K']:.6g} K; physical={physical.ok}", flush=True)
    comparison = score(ref/"ref.gf", work/"t60/case116.gf", probe=41)
    # Spatial comparison holds dt constant; temporal comparison holds mesh fixed.
    spatial_change = float(np.max(np.abs(sampled["fine_mesh"]-sampled["t1"])))
    checks = {
        "analytic_reference_export": ref_error["max_K"] < 1e-5,
        "reference_ascii_series": export_check(ref, TIMES),
        "six_times_within_budget": all(rows[f"t{t:g}"]["error"]["max_K"] <= FIELD_LIMIT_K for t in TIMES),
        "physical_checks": all(r["physical"]["ok"] for r in rows.values()),
        "converged_finite_steps": all(r["diag"]["converged"] and r["diag"]["nonfinite_nodes"] == 0
                                      and r["diag"]["steps"] == round(r["t_s"]/r["dt_s"])
                                      for r in rows.values()),
        "ascii_output_times": all(r["ascii_series"] for r in rows.values()),
        "time_refinement_reduces_error": rows["coarse_dt"]["error"]["max_K"] > rows["medium_dt"]["error"]["max_K"] > rows["t1"]["error"]["max_K"],
        "spatial_change_bounded": spatial_change < .25,
        "transverse_uniformity": all(r["error"]["y_variation_K"] < 1e-6 for r in rows.values()),
        "cooling_monotone_at_samples": all(np.max(sampled[f"t{b:g}"]-sampled[f"t{a:g}"]) < 1e-6
                                           for a, b in zip(TIMES, TIMES[1:])),
        "final_reference_comparison": comparison.max < FIELD_LIMIT_K and comparison.missed == 0,
    }
    return {"case": "case116", "llm_calls": 0, "kind": "offline_fixed_DSL_validation",
            "reference": "ideal_step_analytic_series_interpolated_in_H1_P2",
            "samples": len(POINTS), "field_limit_K": FIELD_LIMIT_K,
            "reference_export_error": ref_error, "spatial_change_K": spatial_change,
            "final_comparison": asdict(comparison), "rounds": rows,
            "checks": checks, "passed": all(checks.values())}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT/"out").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case116_", dir=ROOT/"out"))
    print(f"Artifacts: {work}", flush=True)
    result = verify(work)
    save(work/"verification.json", result)
    if result["passed"]:
        for suffix in ("mesh", "gf", "meta"):
            shutil.copy2(work/"reference"/f"ref.{suffix}", CASE/f"ref.{suffix}")
    for check, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} {check}")
    print(f"Report: {work/'verification.json'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
