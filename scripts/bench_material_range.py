"""Benchmark R1 (material_out_of_range): detection accuracy + repair rate.

Part A — detection (pure sanity_check, no LLM/MFEM):
    labeled real materials (should stay silent) + injected unit errors (should fire)
    → precision / recall / false-positive rate.

Part B — repair (full closed loop, needs LLM + MFEM):
    warning-level faulty DSLs → SANITY_CHECK → SANITY_REPAIR → RUN → DONE?
    → % healed, and whether the healed value is back in range.

Run:
    ./venv/bin/python scripts/bench_material_range.py                 # detection only
    ./venv/bin/python scripts/bench_material_range.py --repair 6      # + repair on 6 cases
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.dsl.schema import HeatDSL

_CODE = "material_out_of_range"

# ---------------------------------------------------------------------------
# labeled data
# ---------------------------------------------------------------------------

# Real, in-scope engineering solids (k W/mK, rho kg/m^3, c J/kgK). All should be
# INSIDE the heuristic band → the rule must stay silent (no false positive).
VALID_MATERIALS: list[tuple[str, dict]] = [
    ("steel",        {"conductivity": 50.0,  "density": 7850.0,  "specific_heat": 490.0}),
    ("copper",       {"conductivity": 400.0, "density": 8960.0,  "specific_heat": 385.0}),
    ("aluminum",     {"conductivity": 237.0, "density": 2700.0,  "specific_heat": 900.0}),
    ("silver",       {"conductivity": 429.0, "density": 10490.0, "specific_heat": 235.0}),  # k near ceiling
    ("titanium",     {"conductivity": 22.0,  "density": 4506.0,  "specific_heat": 520.0}),
    ("brass",        {"conductivity": 109.0, "density": 8530.0,  "specific_heat": 380.0}),
    ("stainless304", {"conductivity": 16.0,  "density": 8000.0,  "specific_heat": 500.0}),
    ("cast_iron",    {"conductivity": 55.0,  "density": 7200.0,  "specific_heat": 460.0}),
    ("lead",         {"conductivity": 35.0,  "density": 11340.0, "specific_heat": 129.0}),  # c near floor
    ("gold",         {"conductivity": 318.0, "density": 19300.0, "specific_heat": 129.0}),
    ("osmium",       {"conductivity": 87.0,  "density": 22590.0, "specific_heat": 130.0}),  # rho near ceiling
    ("concrete",     {"conductivity": 1.4,   "density": 2400.0,  "specific_heat": 880.0}),
    ("glass",        {"conductivity": 1.0,   "density": 2500.0,  "specific_heat": 840.0}),
    ("granite",      {"conductivity": 3.0,   "density": 2700.0,  "specific_heat": 790.0}),
    ("ice",          {"conductivity": 2.2,   "density": 917.0,   "specific_heat": 2100.0}),
    ("silicon",      {"conductivity": 150.0, "density": 2330.0,  "specific_heat": 700.0}),
    ("PVC",          {"conductivity": 0.19,  "density": 1400.0,  "specific_heat": 900.0}),
    ("aerogel",      {"conductivity": 0.02,  "density": 120.0,   "specific_heat": 1000.0}),  # k near floor
]

# Real but out-of-scope exotics: legitimately exceed the "typical solid" band. Reported
# separately as documented precision limits, NOT counted against the main metric.
EXOTIC_MATERIALS: list[tuple[str, dict, str]] = [
    ("diamond",   {"conductivity": 2200.0, "density": 3510.0, "specific_heat": 509.0}, "k=2200 > 500 ceiling"),
    ("graphene",  {"conductivity": 5000.0, "density": 2267.0, "specific_heat": 700.0}, "k=5000 > 500 ceiling"),
]

# Injected gross unit/scale errors (one property pushed clearly out of band). `sev` is the
# expected severity: 'warning' (>10x outside) or 'suggestion' (within 10x). `variant`
# selects the DSL wrapper so single / multi-material / transient code paths are covered.
FAULTY_CASES: list[dict] = [
    {"name": "steel k x1000",      "mat": {"conductivity": 50000.0}, "prop": "conductivity", "sev": "warning", "variant": "single", "true": 50.0},
    {"name": "copper k x1000",     "mat": {"conductivity": 400000.0}, "prop": "conductivity", "sev": "warning", "variant": "single", "true": 400.0},
    {"name": "aluminum k x100",    "mat": {"conductivity": 23700.0}, "prop": "conductivity", "sev": "warning", "variant": "single", "true": 237.0},
    {"name": "titanium k x1000",   "mat": {"conductivity": 22000.0}, "prop": "conductivity", "sev": "warning", "variant": "single", "true": 22.0},
    {"name": "brass k x1000",      "mat": {"conductivity": 109000.0}, "prop": "conductivity", "sev": "warning", "variant": "single", "true": 109.0},
    {"name": "silver k x100",      "mat": {"conductivity": 42900.0}, "prop": "conductivity", "sev": "warning", "variant": "single", "true": 429.0},
    {"name": "steel k /10000",     "mat": {"conductivity": 0.005}, "prop": "conductivity", "sev": "suggestion", "variant": "single"},  # 2x below → suggestion
    {"name": "aerogel k /1000",    "mat": {"conductivity": 0.00002}, "prop": "conductivity", "sev": "warning", "variant": "single"},
    {"name": "concrete k x1000",   "mat": {"conductivity": 1400.0}, "prop": "conductivity", "sev": "suggestion", "variant": "single"},  # 2.8x → suggestion
    {"name": "steel rho x10",      "mat": {"conductivity": 50.0, "density": 78500.0}, "prop": "density", "sev": "suggestion", "variant": "single"},  # 3.1x → suggestion
    {"name": "aluminum rho x100",  "mat": {"conductivity": 237.0, "density": 270000.0}, "prop": "density", "sev": "warning", "variant": "single"},
    {"name": "copper c x100",      "mat": {"conductivity": 400.0, "specific_heat": 38500.0}, "prop": "specific_heat", "sev": "suggestion", "variant": "single"},  # 7.7x → suggestion
    {"name": "steel c /10",        "mat": {"conductivity": 50.0, "specific_heat": 4.9}, "prop": "specific_heat", "sev": "warning", "variant": "single"},
    {"name": "ice c x10",          "mat": {"conductivity": 2.2, "specific_heat": 21000.0}, "prop": "specific_heat", "sev": "suggestion", "variant": "single"},  # 4.2x → suggestion
    {"name": "region steel k x1000", "mat": {"conductivity": 50000.0}, "prop": "conductivity", "sev": "warning", "variant": "region"},
    {"name": "transient rho x1000", "mat": {"conductivity": 50.0, "density": 7.85e6, "specific_heat": 490.0}, "prop": "density", "sev": "warning", "variant": "transient"},
]

# Subtle errors the rule is NOT designed to catch (land inside the band): reported as a
# documented recall limit, not counted against recall.
SUBTLE_CASES: list[dict] = [
    {"name": "steel k x2 (=100)", "mat": {"conductivity": 100.0}},   # 2x, still < 500
    {"name": "copper c x1.2",     "mat": {"conductivity": 400.0, "specific_heat": 462.0}},
]


# ---------------------------------------------------------------------------
# DSL builders (wrap a material into a minimal valid DSL of each variant)
# ---------------------------------------------------------------------------


def _dsl(mat: dict, variant: str) -> HeatDSL:
    if variant == "region":
        return HeatDSL.from_dict({
            "problem": {"type": "steady_heat"},
            "domain": {"dim": 2, "shape": "rectangle", "size": [0.1, 0.1],
                       "mesh": {"element": "quad", "resolution": [16, 16], "backend": "gmsh", "geometry": "generate"}},
            "physics": {"regions": [
                {"name": "block", "box": [0.0, 0.0, 0.1, 0.05], **mat},
                {"name": "copper", "box": [0.0, 0.05, 0.1, 0.1], "conductivity": 400.0},
            ], "boundary": {"bottom": {"type": "dirichlet", "temperature": 100.0},
                            "top": {"type": "dirichlet", "temperature": 0.0}}},
            "numerics": {"solver": {}}, "output": {"name": "bench_mat"},
        })
    if variant == "transient":
        m = {"conductivity": 50.0, "density": 7850.0, "specific_heat": 490.0}
        m.update(mat)
        return HeatDSL.from_dict({
            "problem": {"type": "transient_heat"},
            "domain": {"dim": 2, "shape": "rectangle", "size": [0.1, 0.1],
                       "mesh": {"element": "quad", "resolution": [16, 16]}},
            "physics": {"material": m, "initial_temperature": 20.0,
                        "boundary": {"left": {"type": "dirichlet", "temperature": 100.0}}},
            "numerics": {"solver": {}, "time": {"t_end": 10.0, "dt": 1.0}}, "output": {"name": "bench_mat"},
        })
    # single steady (default)
    m = {"conductivity": 50.0}
    m.update(mat)
    return HeatDSL.from_dict({
        "problem": {"type": "steady_heat"},
        "domain": {"dim": 2, "shape": "rectangle", "size": [0.1, 0.1],
                   "mesh": {"element": "quad", "resolution": [16, 16]}},
        "physics": {"material": m, "boundary": {"left": {"type": "dirichlet", "temperature": 100.0},
                                                "right": {"type": "dirichlet", "temperature": 0.0}}},
        "numerics": {"solver": {}}, "output": {"name": "bench_mat"},
    })


def _fires(dsl: HeatDSL) -> tuple[bool, str | None]:
    for i in sanity_check(dsl).issues:
        if i.code == _CODE:
            return True, i.level
    return False, None


# ---------------------------------------------------------------------------
# Part A — detection
# ---------------------------------------------------------------------------


def run_detection() -> None:
    print("=" * 70)
    print("R1 material_out_of_range — DETECTION accuracy")
    print("=" * 70)

    # negatives: real in-scope materials → must NOT fire
    fp = []
    for name, mat in VALID_MATERIALS:
        fired, _ = _fires(_dsl(mat, "single"))
        if fired:
            fp.append(name)

    # positives: injected gross errors → must fire (record severity correctness too)
    missed, sev_ok = [], 0
    for c in FAULTY_CASES:
        fired, level = _fires(_dsl(c["mat"], c["variant"]))
        if not fired:
            missed.append(c["name"])
        elif level == c["sev"]:
            sev_ok += 1

    n_pos, n_neg = len(FAULTY_CASES), len(VALID_MATERIALS)
    tp = n_pos - len(missed)
    precision = tp / (tp + len(fp)) if (tp + len(fp)) else 0.0
    recall = tp / n_pos if n_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"\n  negatives (real in-scope materials) : {n_neg}")
    print(f"    false positives                    : {len(fp)}  {fp if fp else '(none)'}")
    print(f"  positives (injected gross errors)    : {n_pos}")
    print(f"    detected (recall)                  : {tp}/{n_pos}  {'missed=' + str(missed) if missed else ''}")
    print(f"    severity label correct             : {sev_ok}/{n_pos}")
    print(f"\n  precision = {precision:.3f}   recall = {recall:.3f}   F1 = {f1:.3f}   FP-rate = {len(fp)/n_neg:.3f}")

    # documented limits (not scored)
    print("\n  -- documented limits (not scored) --")
    for name, mat, why in EXOTIC_MATERIALS:
        fired, level = _fires(_dsl(mat, "single"))
        print(f"    exotic {name:9s}: fires={fired} ({level}) — {why}  → out-of-scope FP by design")
    for c in SUBTLE_CASES:
        fired, _ = _fires(_dsl(c["mat"], "single"))
        print(f"    subtle {c['name']:16s}: fires={fired}  → in-band, rule not designed to catch")


# ---------------------------------------------------------------------------
# Part B — repair (LLM + MFEM)
# ---------------------------------------------------------------------------


def _setup_env() -> tuple[str | None, str | None]:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    llm = os.environ.get("ECNU_MODEL") or ("ecnu" if os.environ.get("ECNU_API_KEY") else None)
    mfem = None
    for cand in [Path(os.environ["MFEM_DIR"])] if os.environ.get("MFEM_DIR") else []:
        pass
    for cand in [Path.home() / "Desktop" / "mfem-4.8", ROOT.parent / "mfem-4.8"]:
        if (cand / "build" / "libmfem.a").exists():
            os.environ["MFEM_DIR"] = str(cand)
            mfem = str(cand)
            break
    return llm, mfem


async def run_repair(n: int, repeats: int) -> None:
    from agent_mfem.flow.pipeline import run_repair_loop
    from agent_mfem.llm import LLMClient

    llm_model, mfem = _setup_env()
    print("\n" + "=" * 70)
    print(f"R1 — REPAIR rate (LLM={llm_model}  MFEM={'ok' if mfem else 'MISSING'})")
    print("=" * 70)
    if not llm_model or not mfem:
        print("  need LLM (.env) + MFEM; skipping repair.")
        return

    cases = [c for c in FAULTY_CASES if c["sev"] == "warning" and c["variant"] == "single"][:n]
    op_ok = 0        # operational: healed to DONE + back in range
    phys_ok = 0      # physical: healed value within 2x of the true material property
    total = 0
    print(f"  {'case':20s} {'status':6s} {'healed':>10s} {'true':>8s} {'factor':>7s}  op phys")
    for c in cases:
        for r in range(repeats):
            total += 1
            workdir = ROOT / "workspace" / "bench_r1" / f"{c['name'].replace(' ', '_')}_{r}"
            dsl = _dsl(c["mat"], "single")
            try:
                state = await run_repair_loop(
                    dsl, LLMClient(), workdir,
                    ask_confirm=lambda changes, rationale: True,
                    max_attempts=3, name="bench", llm_diagnose=True, enable_sanity=True,
                )
                done = state["status"] == "done"
                fired_after, _ = _fires(state["dsl"])
                val = getattr(state["dsl"].physics.material, c["prop"])
                true_v = c.get("true")
                factor = max(val / true_v, true_v / val) if (true_v and val) else float("nan")
                op = done and not fired_after
                phys = op and factor <= 2.0
                op_ok += op
                phys_ok += phys
                print(f"  {c['name']:20s} {state['status']:6s} {val:>10g} {true_v:>8g} {factor:>7.1f}   {'Y' if op else 'n'}  {'Y' if phys else 'n'}")
            except Exception as e:  # noqa: BLE001
                print(f"  {c['name']:20s} EXC {type(e).__name__}: {e}")
    if total:
        print(f"\n  operational repair rate (DONE + in-range) = {op_ok}/{total} = {op_ok/total:.2f}")
        print(f"  physical repair rate   (within 2x of true) = {phys_ok}/{total} = {phys_ok/total:.2f}")
        print("  gap = LLM sometimes clips to the range boundary instead of recovering the real value")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repair", type=int, default=0, metavar="N", help="run repair loop on N warning cases (needs LLM+MFEM)")
    ap.add_argument("--repeats", type=int, default=1, help="repeat each repair case R times (LLM nondeterminism)")
    args = ap.parse_args()

    run_detection()
    if args.repair > 0:
        asyncio.run(run_repair(args.repair, args.repeats))


if __name__ == "__main__":
    main()
