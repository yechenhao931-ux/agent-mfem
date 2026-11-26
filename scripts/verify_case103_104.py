"""Build independent analytic references and verify case103/104 without an LLM.

The example DSLs are offline solver fixtures, never answers sent to the Agent.
Budgets below are engineering regression limits, not calibrated NL thresholds.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import AccuracyPolicy, assess
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.compare_fields import score

EXAMPLES = {
    103: "steady_heat_layer_source_convection_2d.json",
    104: "transient_heat_four_side_cooling_2d.json",
}


def layer_flux(x: float) -> float:
    a, b, k1, k2, q, h = .08, .12, 10, 50, 1e5, 25
    f0 = (h * (100 - 20 - q*a*a/(2*k1) - q*a*b/k2) - q*a) / (1+h*(a/k1+b/k2))
    return f0 + q * min(x, a)


def layer_temperature(x: float, y: float) -> float:
    f0, q, a = layer_flux(0), 1e5, .08
    if x <= a:
        return 100 - (f0*x + q*x*x/2)/10
    interface = 100 - (f0*a + q*a*a/2)/10
    return interface - layer_flux(a)*(x-a)/50


def cooling_temperature(x: float, y: float, t: float = 100, terms: int = 20) -> float:
    if t <= 0 or terms < 1:
        raise ValueError("The truncated cooling series is only evaluated for positive time/terms")
    alpha = 50/(7850*460)
    def factor(pos, length):
        return sum(4/(n*math.pi) * math.sin(n*math.pi*pos/length)
                   * math.exp(-alpha*(n*math.pi/length)**2*t)
                   for n in range(1, 2*terms, 2))
    return 20 + 80*factor(x, .2)*factor(y, .1)


def run(command, cwd):
    result = subprocess.run([str(v) for v in command], cwd=cwd,
                            capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError(f"{command}:\n{result.stdout}\n{result.stderr}")
    return result.stdout


def analytic_error(gf: Path, case: int) -> dict:
    points = sample_grid([.2, .1], 41)
    values = probe_field(gf.with_suffix(".mesh"), gf, points)
    exact = layer_temperature if case == 103 else cooling_temperature
    expected = [exact(x, y) for x, y in points]
    if any(v is None or not math.isfinite(v) for v in values):
        raise RuntimeError(f"Missing or nonfinite field samples in {gf}")
    errors = [a-b for a, b in zip(values, expected)]
    span = max(expected)-min(expected)
    return {"max_kelvin": max(abs(e) for e in errors),
            "rms_kelvin": math.sqrt(sum(e*e for e in errors)/len(errors)),
            "relative_max": max(abs(e) for e in errors)/span,
            "reference_span_kelvin": span, "samples": len(points)}


def verify(case: int, work: Path) -> dict:
    directory = ROOT / "case" / f"case{case}"
    print(f"case{case}: build independent analytic reference", flush=True)
    base = work/"reference"
    base.mkdir()
    if case == 103:
        run([gmsh_bin(), directory/"layers.geo", "-2", "-format", "msh22",
             "-v", "2", "-o", base/"layers.msh"], base)
    ok, log, binary = compile_cpp(directory/"reference.cpp")
    if not ok:
        raise RuntimeError(log)
    print(run([binary], base).strip(), flush=True)
    reference_error = analytic_error(base/"ref.gf", case)
    if reference_error["max_kelvin"] > 1e-4:
        raise RuntimeError(f"Reference interpolation error too large: {reference_error}")
    reference = base
    refined_reference_error = None
    if case == 104:
        fine = work/"reference_refined"
        fine.mkdir(parents=True)
        run([binary, "-nx", "64"], fine)
        reference = fine
        refined_reference_error = analytic_error(fine/"ref.gf", case)
        if refined_reference_error["max_kelvin"] > 1e-4:
            raise RuntimeError("Refined analytic reference failed interpolation check")

    raw = json.loads((ROOT/"examples"/EXAMPLES[case]).read_text())
    results = {}
    variants = ["baseline", "h_refined", "p2", "negative"]
    if case == 104:
        variants.append("time_refined")
    for variant in variants:
        changed = copy.deepcopy(raw)
        if variant == "h_refined":
            changed["domain"]["mesh"]["refine"] = 1
        elif variant == "p2":
            changed["numerics"]["fem"]["order"] = 2
        elif variant == "time_refined":
            # Offline time-error study only, NOT an allowed Agent repair.
            changed["numerics"]["fem"]["order"] = 2
            changed["numerics"]["time"]["dt"] = .25
            changed["output"]["save_every"] = 20
        elif variant == "negative":
            if case == 103:
                changed["physics"]["regions"][0]["source"] = 0
            else:
                for face in ("top", "bottom"):
                    changed["physics"]["boundary"][face] = {"type": "neumann", "flux": 0}
        dsl = HeatDSL.from_dict(changed)
        target = work/variant
        print(f"case{case}: {variant}", flush=True)
        rep = probe_dsl(dsl, target, name="solution", dump_solution=True,
                        estimate_error=True, timeout=180)
        if not rep.ok or not rep.diag.get("converged") or rep.diag.get("nonfinite_nodes"):
            raise RuntimeError(rep.compile_log + rep.stderr + rep.stdout)
        error = analytic_error(target/"solution.gf", case)
        comparison = score(reference/"ref.gf", target/"solution.gf", probe=41)
        if not math.isfinite(comparison.rel_max):
            raise RuntimeError("Reference-field comparison is not finite")
        zz = assess(dsl, rep.diag, AccuracyPolicy()).as_dict()
        if zz["status"] not in ("satisfied", "needs_refinement"):
            raise RuntimeError(f"No usable ZZ evidence: {zz}")
        expected_steps = 400 if variant == "time_refined" else 200
        if case == 104 and zz["sample_count"] != expected_steps:
            raise RuntimeError("Missing per-step ZZ evidence")
        results[variant] = {"analytic_error": error, "reference_field_relative_max": comparison.rel_max,
                            "zz": zz, "ndofs": rep.diag.get("ndofs")}
        print(f"  Max/analytic span={error['relative_max']:.6%}; ZZ={zz['relative_indicator']:.6%}", flush=True)

    # Hold thresholds fixed; reference and negative controls must not be omitted.
    limit = .02
    checks = {
        "improved_fields_within_budget": all(results[k]["analytic_error"]["relative_max"] <= limit
                                            for k in ("h_refined", "p2")),
        "h_reduces_reference_error": results["h_refined"]["analytic_error"]["relative_max"]
                                     < results["baseline"]["analytic_error"]["relative_max"],
        "missing_physics_negative_rejected": results["negative"]["analytic_error"]["relative_max"] > limit,
        "h_reduces_spatial_indicator": results["h_refined"]["zz"]["relative_indicator"]
                                        < results["baseline"]["zz"]["relative_indicator"],
    }
    if case == 103:
        checks["p2_reproduces_piecewise_quadratic"] = results["p2"]["analytic_error"]["max_kelvin"] < 1e-6
    else:
        checks["time_refinement_reduces_p2_error"] = results["time_refined"]["analytic_error"]["relative_max"] < results["p2"]["analytic_error"]["relative_max"]
    summary = {"case": case, "reference_kind": "analytic_field_interpolated_in_H1",
               "reference_interpolation": reference_error, "refined_reference_interpolation": refined_reference_error,
               "results": results, "relative_max_budget": limit, "checks": checks,
               "baseline_within_budget": results["baseline"]["analytic_error"]["relative_max"] <= limit,
               "passed": all(checks.values()), "remote_llm_used": False,
               "note": "Fixed-DSL solver validation, not an Agent repair experiment or complete geometry acceptance."}
    (work/"verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(103, 104), action="append")
    args = parser.parse_args()
    base = ROOT/"out"
    base.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case103_104_", dir=base))
    results = []
    for case in args.case or [103, 104]:
        target = work/f"case{case}"
        target.mkdir()
        results.append(verify(case, target))
    print(f"Verification reports: {work}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
