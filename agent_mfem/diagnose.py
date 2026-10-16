"""PHYS_CHECK + DIAGNOSE: interpret a RunReport (the FSM's two analysis states).

Deterministic, rule-based, no LLM (an LLM pass can refine later). Two steps:

- `phys_check(diag, dsl)` — is the *result* physically sane? Converged, finite,
  and (for pure conduction) within the maximum-principle envelope set by the
  boundary temperatures. Returns the failed checks.
- `diagnose(report, dsl, phys)` — classify a failure into A/B/C (see FLOW §3.5.3)
  and reverse-locate the DSL fields to suspect. Compile failures reverse-map
  through the render `field_map`; runtime/physical failures map by class.

The `Diagnosis.suspect_fields` is the whitelist the REPAIR step is allowed to edit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent_mfem.dsl import HeatDSL, render
from agent_mfem.dsl.schema import GaussianSource
from agent_mfem.runner import RunReport

_BLOWUP = 1e7  # |T| beyond this is a blow-up even if technically finite


# ----------------------------------------------------------------------------
# PHYS_CHECK
# ----------------------------------------------------------------------------


@dataclass
class PhysCheck:
    ok: bool
    failures: list[str] = field(default_factory=list)
    expected_bounds: tuple[float, float] | None = None


def _bc_temps(dsl: HeatDSL) -> list[float]:
    """Prescribed temperatures: Dirichlet values + convection ambients."""
    temps: list[float] = []
    for bc in dsl.physics.boundary.values():
        if bc.type == "dirichlet":
            temps.append(bc.temperature)
        elif bc.type == "convection":
            temps.append(bc.t_inf)
    return temps


def _has_source(dsl: HeatDSL) -> bool:
    # A prescribed flux is an energy input/output even when every body source
    # is zero. Either sign invalidates the ambient-only temperature envelope.
    if any(bc.type == "neumann" and bc.flux != 0.0
           for bc in dsl.physics.boundary.values()):
        return True
    if dsl.physics.surface_sources:
        return True
    if dsl.physics.regions:
        return any(r.source != 0.0 for r in dsl.physics.regions)
    src = dsl.physics.source
    if isinstance(src, GaussianSource):
        return src.amplitude != 0.0
    return src.value != 0.0


def phys_check(diag: dict | None, dsl: HeatDSL) -> PhysCheck:
    """Judge a solved temperature field for physical plausibility."""
    if not diag:
        return PhysCheck(False, ["no_diag"])

    failures: list[str] = []
    if diag.get("nonfinite_nodes", 0) > 0:
        failures.append(f"nonfinite_nodes={diag['nonfinite_nodes']}")
    if not diag.get("converged", False):
        failures.append(
            f"not_converged (iters={diag.get('iterations')}, res={diag.get('final_residual')})"
        )

    tmin, tmax = diag.get("T_min"), diag.get("T_max")
    temps = _bc_temps(dsl)
    bounds = (min(temps), max(temps)) if temps and not _has_source(dsl) else None
    if tmin is not None and tmax is not None:
        if bounds:
            # Maximum principle: pure conduction stays within boundary temps.
            lo, hi = bounds
            tol = max(1.0, 0.01 * (hi - lo))
            if tmin < lo - tol or tmax > hi + tol:
                failures.append(f"out_of_bounds T=[{tmin}, {tmax}] expected~[{lo}, {hi}]")
        elif abs(tmax) > _BLOWUP or abs(tmin) > _BLOWUP:
            failures.append(f"blowup T=[{tmin}, {tmax}]")

    return PhysCheck(not failures, failures, bounds)


# ----------------------------------------------------------------------------
# DIAGNOSE
# ----------------------------------------------------------------------------


@dataclass
class Diagnosis:
    phase: str  # "compile" | "run" | "physical"
    category: str  # "A" repairable | "B" capability gap | "C" framework/render bug
    klass: str  # compile_error | crash | timeout | not_converged | nan | out_of_bounds
    evidence: str
    suspect_fields: list[str] = field(default_factory=list)
    root_cause: str = ""  # filled by the optional LLM diagnoser; "" for the rule baseline


def _material_fields(dsl: HeatDSL) -> list[str]:
    fields = ["physics.regions"] if dsl.physics.regions else ["physics.material", "physics.source"]
    if dsl.physics.surface_sources:
        fields.append("physics.surface_sources")
    return fields


_SOLVER = ["numerics.solver.type", "numerics.solver.preconditioner",
           "numerics.solver.tol", "numerics.solver.max_iter"]


def _suspect(klass: str, dsl: HeatDSL) -> list[str]:
    if klass == "timeout":
        return _SOLVER + ["domain.mesh.resolution"]
    if klass == "not_converged":
        return _SOLVER
    if klass == "nan":
        return _material_fields(dsl) + ["physics.boundary"] + _SOLVER
    if klass == "out_of_bounds":
        return ["physics.boundary"] + _material_fields(dsl)
    if klass == "crash":
        return ["physics.boundary"] + _SOLVER
    return []


def _tail(s: str, n: int = 2048) -> str:
    s = (s or "").strip()
    return s[-n:]


def _compile_error_lines(log: str) -> set[int]:
    return {int(n) for n in re.findall(r"\.cpp:(\d+):", log or "")}


def _locate_compile_fields(log: str, field_map: dict[str, list[tuple[int, int]]]) -> list[str]:
    """Reverse-map compiler error line numbers to DSL field paths via field_map."""
    lines = _compile_error_lines(log)
    hits: list[str] = []
    for path, ranges in field_map.items():
        if any(a <= ln <= b for (a, b) in ranges for ln in lines):
            hits.append(path)
    return hits


def _phys_klass(failures: list[str]) -> str:
    joined = " ".join(failures)
    if "nonfinite" in joined or "blowup" in joined:
        return "nan"
    if "not_converged" in joined:
        return "not_converged"
    return "out_of_bounds"


def diagnose(
    report: RunReport, dsl: HeatDSL, phys: PhysCheck | None = None
) -> Diagnosis | None:
    """Classify a failed RunReport (+ optional phys verdict) into a Diagnosis.

    Returns None when there is nothing to fix (compiled, ran, physically sane).
    """
    if report.phase == "compile":
        # A *validated* DSL that won't compile points at a render bug, not the
        # DSL (category C). field_map still tells which field's lines broke.
        fields = _locate_compile_fields(report.compile_log, report.field_map or render(dsl).field_map)
        return Diagnosis("compile", "C", "compile_error", _tail(report.compile_log), fields)

    if report.phase == "run":
        if report.timed_out:
            return Diagnosis("run", "A", "timeout", "execution timed out", _suspect("timeout", dsl))
        ev = _tail(report.stderr) or f"exit code {report.returncode}"
        return Diagnosis("run", "A", "crash", ev, _suspect("crash", dsl))

    # phase == "done": defer to the physical check
    if phys is None or phys.ok:
        return None
    klass = _phys_klass(phys.failures)
    return Diagnosis("physical", "A", klass, "; ".join(phys.failures), _suspect(klass, dsl))
