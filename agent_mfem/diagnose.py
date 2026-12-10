"""PHYS_CHECK + DIAGNOSE: interpret a RunReport (the FSM's two analysis states).

Deterministic, rule-based, no LLM (an LLM pass can refine later). Two steps:

- `phys_check(diag, dsl)` — is the *result* physically sane? Converged, finite,
  and (for pure conduction) within the maximum-principle envelope set by the
  boundary and (for transient heat) initial temperatures. Returns the failed checks.
- `diagnose(report, dsl, phys)` — classify a failure into A/B/C (see FLOW §3.5.3)
  and reverse-locate the DSL fields to suspect. Compile failures reverse-map
  through the render `field_map`; runtime/physical failures map by class.

The `Diagnosis.suspect_fields` is the whitelist the REPAIR step is allowed to edit.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field

from agent_mfem.dsl import HeatDSL, render
from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.piecewise_expression import PiecewiseExpression
from agent_mfem.dsl.schema import GaussianSource, TimeExpression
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


def _temperature_check_horizon(dsl: HeatDSL) -> float:
    time = dsl.numerics.time
    return time.simulation_horizon() if time and dsl.problem.type == "transient_heat" else 0.0


def _bc_temps(dsl: HeatDSL) -> list[float]:
    """Prescribed temperatures: Dirichlet values + convection ambients."""
    temps: list[float] = []
    for face, bc in dsl.physics.boundary.items():
        if bc.type in ("dirichlet", "convection"):
            value = bc.temperature if bc.type == "dirichlet" else bc.t_inf
            if isinstance(value, (FieldExpression, PiecewiseExpression)):
                temps.extend(value.bounds(
                    dsl.domain.origin, dsl.domain.size, t_end=_temperature_check_horizon(dsl), face=face,
                ))
            elif isinstance(value, TimeExpression):
                temps.extend(value.bounds(0.0, _temperature_check_horizon(dsl)))
            else:
                temps.append(value)
    return temps


def _has_source(dsl: HeatDSL) -> bool:
    # A prescribed flux is an energy input/output even when every body source
    # is zero. Either sign invalidates the ambient-only temperature envelope.
    for bc in dsl.physics.boundary.values():
        if bc.type == 'neumann':
            flux = bc.flux
            if isinstance(flux,TimeExpression):
                if flux.bounds(0.0, _temperature_check_horizon(dsl)) != (0.0, 0.0):
                    return True
            elif flux!=0.:
                return True
    if dsl.physics.surface_sources:
        return True
    if dsl.physics.regions:
        return any(r.source != 0.0 for r in dsl.physics.regions)
    src = dsl.physics.source
    if isinstance(src, GaussianSource):
        return src.amplitude != 0.0
    if isinstance(src, (FieldExpression, PiecewiseExpression)):
        bounds = src.bounds(dsl.domain.origin, dsl.domain.size, t_end=_temperature_check_horizon(dsl))
        return bounds != (0.0, 0.0)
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
    if dsl.problem.type == "transient_heat":
        initial = dsl.physics.initial_temperature
        if isinstance(initial, FieldExpression):
            temps.extend(initial.bounds(dsl.domain.origin, dsl.domain.size))
        else:
            temps.append(initial)
    bounds = (min(temps), max(temps)) if temps and not _has_source(dsl) else None
    if tmin is not None and tmax is not None:
        if bounds:
            # Transient conduction also retains heat from its initial state.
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
    measurements: dict = field(default_factory=dict)
    attempt_history: list[dict] = field(default_factory=list)


def numerical_context(report: RunReport, dsl: HeatDSL) -> dict:
    """Measured solver facts and explicitly labelled nominal mesh dimensions."""
    diag = report.diag or {}
    mesh = dsl.domain.mesh
    sizes = [length / cells / (2 ** mesh.refine)
             for length, cells in zip(dsl.domain.size, mesh.resolution)]
    residual, rhs = diag.get("true_residual_l2"), diag.get("rhs_l2")
    valid = (report.ok and report.phase == "done"
             and diag.get("residual_norm") == "l2_unpreconditioned_eliminated_system"
             and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (residual, rhs)))
    iterations = diag.get("iterations", diag.get("last_iterations"))
    return {
        "solver": {"config": dsl.numerics.solver.model_dump(),
                   "reported_converged": diag.get("converged"), "iterations": iterations,
                   "iteration_scope": ("worst_step" if dsl.problem.type == "transient_heat" and "iterations" in diag
                                       else "last_step" if dsl.problem.type == "transient_heat" else "solve"),
                   "iteration_limit_reached": isinstance(iterations, int) and iterations >= dsl.numerics.solver.max_iter,
                   "internal_initial_norm": diag.get("initial_residual"),
                   "internal_final_norm": diag.get("final_residual", diag.get("last_residual")),
                   "true_residual_available": valid,
                   "residual_scope": diag.get("residual_scope", "solve"),
                   "true_relative_residual": residual/rhs if valid and rhs > 0 else None},
        "mesh": {"backend": mesh.backend, "element": mesh.element,
                 "domain_size_m": list(dsl.domain.size), "resolution": list(mesh.resolution),
                 "refine": mesh.refine, "nominal_cell_sizes_m": sizes,
                 "nominal_aspect_ratio": max(sizes)/min(sizes),
                 "spacing_basis": "cartesian" if mesh.backend == "builtin" else "density_hint_only",
                 "actual_element_quality": "not_measured", "condition_number": "not_measured",
                 "dofs": diag.get("ndofs"), "elements": diag.get("num_elements"),
                 "essential_tdofs": diag.get("essential_tdofs"), "order": dsl.numerics.fem.order},
    }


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
        return Diagnosis("compile", "C", "compile_error", _tail(report.compile_log), fields,
                         measurements=numerical_context(report, dsl))

    if report.phase == "run":
        if report.timed_out:
            return Diagnosis("run", "A", "timeout", "execution timed out", _suspect("timeout", dsl),
                             measurements=numerical_context(report, dsl))
        ev = _tail(report.stderr) or f"exit code {report.returncode}"
        return Diagnosis("run", "A", "crash", ev, _suspect("crash", dsl),
                         measurements=numerical_context(report, dsl))

    # phase == "done": defer to the physical check
    if phys is None or phys.ok:
        return None
    klass = _phys_klass(phys.failures)
    return Diagnosis("physical", "A", klass, "; ".join(phys.failures), _suspect(klass, dsl),
                     measurements=numerical_context(report, dsl))
