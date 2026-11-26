"""Offline NAFEMS T4 verification; no LLM, no autonomous repair claim.

Build independent P2 references, check refinement and published point E, run
an Agent-rendered DSL, then install validated ref.mesh/ref.gf for repeat_case.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy, assess
from agent_mfem.dsl import HeatDSL
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.compare_fields import score

CASE = ROOT / "case/case113"
EXAMPLE = ROOT / "examples/steady_heat_nafems_t4_2d.json"
TARGET_C = 18.3  # Published rounded target, never supplied to online agents.
POINT = [.6, .2]
POINT_TOL = .03  # Project acceptance choice, NOT a NAFEMS-prescribed tolerance.


def point_check(value: float | None) -> dict:
    valid = value is not None and math.isfinite(value)
    error = abs(value - TARGET_C) / TARGET_C if valid else None
    return {"temperature_C": value if valid else None, "target_C": TARGET_C,
            "relative_error": error, "limit": POINT_TOL,
            "passed": valid and error <= POINT_TOL}


def point_result(folder: Path, stem: str) -> dict:
    return point_check(probe_field(folder / f"{stem}.mesh", folder / f"{stem}.gf", [POINT])[0])


def verify(work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CASE / "reference.cpp", work / "reference_solver.cpp")
    ok, log, binary = compile_cpp(work / "reference_solver.cpp")
    (work / "compile.log").write_text(log)
    if not ok:
        raise RuntimeError(log)
    refs = {}
    for label, nx, ny in (("reference", 96, 160), ("reference_refined", 144, 240)):
        folder = work / label
        folder.mkdir()
        print(f"{label}: {nx} x {ny}, P2", flush=True)
        run = subprocess.run([str(binary), "-nx", str(nx), "-ny", str(ny)],
                             cwd=folder, capture_output=True, text=True, timeout=120)
        (folder / "stdout.log").write_text(run.stdout)
        (folder / "stderr.log").write_text(run.stderr)
        if run.returncode:
            raise RuntimeError(f"{label}: {run.stderr}\n{run.stdout}")
        refs[label] = {"solver": json.loads(run.stdout), "point_E": point_result(folder, "ref")}
    reference_change = score(work / "reference_refined", work / "reference", probe=41)
    point_change = abs(refs["reference"]["point_E"]["temperature_C"] -
                       refs["reference_refined"]["point_E"]["temperature_C"]) / TARGET_C
    raw = json.loads(EXAMPLE.read_text())
    candidates = {}
    for label, order in (("candidate", 1), ("p2", 2)):
        raw["numerics"]["fem"]["order"] = order
        dsl = HeatDSL.from_dict(raw)
        folder = work / label
        print(f"{label}: Agent renderer, 32 x 32, P{order} (offline)", flush=True)
        run = probe_dsl(dsl, folder, name="case113", timeout=120,
                        dump_solution=True, estimate_error=True)
        (folder / "dsl.json").write_text(json.dumps(dsl.normalized(), indent=2))
        (folder / "stdout.log").write_text(run.stdout)
        (folder / "stderr.log").write_text(run.stderr)
        candidate = {"run_ok": run.ok, "diag": run.diag,
                     "zz": assess(dsl, run.diag, AccuracyPolicy()).as_dict()}
        if run.ok and (folder / "case113.gf").is_file():
            candidate["point_E"] = point_result(folder, "case113")
            difference = score(work / "reference_refined", folder, probe=41)
            candidate["field_relative_max"] = difference.rel_max
            candidate["field_max_K"] = difference.max
            candidate["reference_span_K"] = difference.span
        candidate["field_passed"] = candidate.get("field_relative_max", math.inf) <= .03
        candidates[label] = candidate
    checks = {
        "reference_point_target": all(r["point_E"]["passed"] for r in refs.values()),
        "reference_point_refinement": point_change <= .001,
        "reference_field_refinement": reference_change.rel_max <= .005,
        "candidates_converged": all(c["run_ok"] and (c["diag"] or {}).get("converged") is True for c in candidates.values()),
        "candidates_point_target": all(c.get("point_E", {}).get("passed", False) for c in candidates.values()),
        "p2_field_error": candidates["p2"]["field_passed"],
        "p2_improves_field": candidates["p2"].get("field_relative_max", math.inf) < candidates["candidate"].get("field_relative_max", 0),
        "candidates_zz_available": all(c["zz"]["status"] in ("satisfied", "needs_refinement") for c in candidates.values()),
    }
    return {"case": "case113", "experiment_type": "offline_renderer_and_reference_verification",
            "llm_calls": 0, "references": refs,
            "reference_point_relative_change": point_change,
            "reference_field_relative_max_change": reference_change.rel_max,
            "reference_field_max_change_K": reference_change.max,
            "reference_span_K": reference_change.span,
            "candidates": candidates, "checks": checks, "passed": all(checks.values()),
            "note": "Verification requires the refined reference and P2 field to pass; baseline failure is retained. Point, field and ZZ metrics are distinct. P2 is a scripted comparison, not LLM repair."}


def main() -> int:
    parent = ROOT / "out"
    parent.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case113_", dir=parent))
    print(f"Artifacts: {work}", flush=True)
    result = verify(work)
    report = work / "verification.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    for name, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    if result["passed"]:
        for suffix in ("mesh", "gf"):
            shutil.copy2(work / "reference_refined" / f"ref.{suffix}", CASE / f"ref.{suffix}")
        print("Validated fine reference installed in case/case113 (reference pair included in version control).")
    print(f"Report: {report}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
