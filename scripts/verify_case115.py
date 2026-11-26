"""Offline steady thin-strip benchmark; scripted attempts, no LLM calls.

Independently assemble/solve Q1 in SciPy, export with MFEM, verify refinement
and export roundtrip, then compare four Agent-rendered configurations.
"""
from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.result_review import ReviewPolicy, evidence_for, save
from agent_mfem.runner import compile_cpp, probe_dsl

CASE = ROOT / "case/case115"
EXAMPLE = ROOT / "examples/steady_heat_thin_strip_2d.json"
POLICY = ReviewPolicy(max_iterations=5000)
FIELD_LIMIT_K = .4  # 0.5% of the prescribed 80 K boundary difference.
REFERENCE_CHANGE_LIMIT_K = .01
POINTS = sample_grid([.1, .00001], 81)
VARIANTS = (("initial", "cg", 1000, [400, 8]),
            ("more_iterations", "cg", 5000, [400, 8]),
            ("gmres", "gmres", 5000, [400, 8]),
            ("redistributed_mesh", "cg", 5000, [400, 1]))


def initial_dsl() -> HeatDSL:
    return HeatDSL.model_validate_json(EXAMPLE.read_text())


def variant_dsl(method, iterations, resolution) -> HeatDSL:
    raw = initial_dsl().normalized()
    raw["domain"]["mesh"]["resolution"] = list(resolution)
    raw["numerics"]["solver"].update(type=method, max_iter=iterations)
    return HeatDSL.model_validate(raw)


def frozen_problem(dsl: HeatDSL) -> dict:
    raw = dsl.normalized()
    raw["domain"]["mesh"].pop("resolution")
    raw["numerics"].pop("solver")
    return raw


def matrices(n: int, length: float):
    dx = length/n
    diag = np.full(n+1, 2.); diag[[0, -1]] = 1.
    stiffness = sparse.diags([-np.ones(n)/dx, diag/dx, -np.ones(n)/dx], [-1, 0, 1])
    mass = sparse.diags([np.full(n, dx/6), diag*dx/3, np.full(n, dx/6)], [-1, 0, 1])
    return mass, stiffness


def solve_reference(nx: int, ny: int, *, h: float = 10):
    """Independent tensor Q1 assembly; h=0 supports an exact linear regression."""
    mx, kx = matrices(nx, .1)
    my, ky = matrices(ny, .00001)
    top = sparse.csr_matrix(([1.], ([ny], [ny])), shape=(ny+1, ny+1))
    a = (200*(sparse.kron(my, kx)+sparse.kron(ky, mx)) + h*sparse.kron(top, mx)).tocsr()
    indices = np.arange((nx+1)*(ny+1)).reshape(ny+1, nx+1)
    fixed = np.concatenate([indices[:, 0], indices[:, -1]])
    free = indices[:, 1:-1].ravel()
    # Ambient-shifted temperature: zero Robin load; left=80, right=0.
    u = np.zeros(indices.size); u[indices[:, 0]] = 80.
    b = -(a[free][:, fixed] @ u[fixed])
    af = a[free][:, free].tocsc()
    u[free] = spsolve(af, b)
    residual = float(np.linalg.norm(af @ u[free]-b)/np.linalg.norm(b))
    temperature = u.reshape(ny+1, nx+1)+20
    if not np.isfinite(temperature).all() or not np.isfinite(residual) or residual > 1e-10:
        raise ValueError(f"Invalid reference residual/field: {residual}")
    return temperature, {"nx": nx, "ny": ny, "dofs": int(u.size),
                         "free_system_relative_residual": residual}


def sample_reference(temperature, points=POINTS):
    ny, nx = np.array(temperature.shape)-1
    interpolate = RegularGridInterpolator((np.linspace(0, .00001, ny+1),
                                           np.linspace(0, .1, nx+1)), temperature)
    return interpolate(np.asarray(points)[:, [1, 0]])


def sample_field(folder: Path, stem: str):
    values = probe_field(folder / f"{stem}.mesh", folder / f"{stem}.gf", POINTS)
    if len(values) != len(POINTS) or any(v is None or not np.isfinite(v) for v in values):
        raise ValueError(f"Missing/nonfinite field samples: {folder}")
    return np.asarray(values)


def field_check(values, reference):
    differences = np.asarray(values)-np.asarray(reference)
    maximum = float(np.max(np.abs(differences)))
    return {"max_error_K": maximum, "rms_K": float(np.sqrt(np.mean(differences**2))),
            "relative_to_80K": maximum/80, "limit_K": FIELD_LIMIT_K,
            "passed": bool(np.isfinite(differences).all() and maximum <= FIELD_LIMIT_K)}


def check_ascii(folder: Path) -> bool:
    files = list(folder.rglob("*.vtu"))
    if not files or not list(folder.rglob("*.pvd")):
        return False
    return all((arrays := list(ET.parse(file).iter("DataArray"))) and
               all(a.get("format") == "ascii" for a in arrays) for file in files)


def verify(work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CASE / "export_reference.cpp", work / "export_reference.cpp")
    ok, log, binary = compile_cpp(work / "export_reference.cpp")
    (work / "compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    refs, samples = {}, {}
    for label, nx, ny in (("reference", 1600, 16), ("reference_fine", 3200, 24)):
        print(f"Independent SciPy Q1 reference: {nx} x {ny}", flush=True)
        folder = work / label
        folder.mkdir()
        field, info = solve_reference(nx, ny)
        np.savez_compressed(folder / "reference.npz", temperature=field)
        np.savetxt(folder / "nodal_values.txt", field.ravel(), fmt="%.17g", header=f"{nx} {ny}", comments="")
        proc = subprocess.run([str(binary), str(folder / "nodal_values.txt")], cwd=folder,
                              capture_output=True, text=True, timeout=60)
        (folder / "stdout.log").write_text(proc.stdout)
        (folder / "stderr.log").write_text(proc.stderr)
        if proc.returncode:
            raise RuntimeError(f"Reference export failed: {proc.stderr}")
        samples[label] = sample_reference(field)
        info["export_max_error_K"] = float(np.max(np.abs(sample_field(folder, "ref")-samples[label])))
        info["ascii_export"] = check_ascii(folder)
        refs[label] = info
    change = float(np.max(np.abs(samples["reference"]-samples["reference_fine"])))
    rows = []
    for label, method, iterations, resolution in VARIANTS:
        dsl = variant_dsl(method, iterations, resolution)
        folder = work / label
        print(f"Scripted configuration: {label} ({resolution}, {method}, {iterations})", flush=True)
        run = probe_dsl(dsl, folder, name="solve", timeout=60, dump_solution=True, max_dofs=200000)
        save(folder / "dsl.json", dsl.normalized())
        save(folder / "run_report.json", asdict(run))
        evidence = evidence_for(run, dsl, POLICY)
        row = {"name": label, "solver": dsl.numerics.solver.model_dump(), "resolution": resolution,
               "sanity": [i.as_dict() for i in sanity_check(dsl).issues], "evidence": evidence,
               "problem_preserved": frozen_problem(dsl) == frozen_problem(initial_dsl()),
               "ascii_export": check_ascii(folder)}
        if run.ok:
            row["field_error"] = field_check(sample_field(folder, "case115"), samples["reference_fine"])
        rows.append(row)
        save(work / "attempts.json", rows)
        print(f"  residual={evidence['E_residual']['relative']}, accepted={evidence['algebraic_acceptance']}", flush=True)
    checks = {
        "reference_refinement": change <= REFERENCE_CHANGE_LIMIT_K,
        "reference_export_roundtrip": all(r["export_max_error_K"] <= 1e-8 for r in refs.values()),
        "three_initial_nonconvergences": all(r["evidence"]["E_solver"]["reported_converged"] is False for r in rows[:3]),
        "three_initial_field_failures": all(not r.get("field_error", {}).get("passed", True) for r in rows[:3]),
        "recovery_algebraic": rows[-1]["evidence"]["algebraic_acceptance"],
        "recovery_field_accuracy": rows[-1].get("field_error", {}).get("passed", False),
        "physics_preserved": all(r["problem_preserved"] for r in rows),
        "ascii_exports": all(r["ascii_export"] for r in [*rows, *refs.values()]),
    }
    return {"case": "case115", "decision_source": "offline_scripted_configurations", "llm_calls": 0,
            "sanity_applied": False, "policy": POLICY.model_dump(), "references": refs,
            "reference_change_K": change, "reference_change_limit_K": REFERENCE_CHANGE_LIMIT_K,
            "samples": len(POINTS), "field_limit_K": FIELD_LIMIT_K, "normalization_K": 80,
            "rounds": rows, "checks": checks, "passed": all(checks.values())}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    (ROOT / "out").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case115_", dir=ROOT / "out"))
    print(f"Artifacts: {work}", flush=True)
    try:
        result = verify(work)
        save(work / "verification.json", result)
        if result["passed"]:
            for suffix in ("mesh", "gf"):
                shutil.copy2(work / "reference_fine" / f"ref.{suffix}", CASE / f"ref.{suffix}")
            print("Verified reference mesh/GF installed in case/case115.")
        for name, passed in result["checks"].items():
            print(f"{'PASS' if passed else 'FAIL'} {name}")
        print(f"Report: {work / 'verification.json'}")
        return 0 if result["passed"] else 1
    except Exception as exc:
        save(work / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
