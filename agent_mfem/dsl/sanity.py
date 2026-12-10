"""Domain-level sanity checks for validated heat DSL documents.

These checks are intentionally separate from ``schema.py``.  The schema enforces
hard validity (types, dimensions, well-posedness); sanity checks estimate whether
a valid setup is numerically meaningful enough to trust.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from math import ceil, sqrt
from pathlib import Path
from typing import Any, Literal

from agent_mfem.dsl.faces import FACE_TANGENT_AXES
from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.piecewise_expression import PiecewiseExpression
from agent_mfem.dsl.schema import DirichletBC, GaussianSource, HeatDSL, SlitSurfaceSource


Severity = Literal["error", "warning", "suggestion"]


# Typical property ranges for common solids.  These are heuristic unit-error
# tripwires, not hard physical limits: schema.py already rejects non-positive
# values, so these catch the *magnitude* mistakes it cannot (e.g. entering
# 50000 W/(m·K) instead of 50 — a metre/millimetre or W/mW unit slip).
_MATERIAL_RANGES: dict[str, tuple[float, float]] = {
    "conductivity": (0.01, 500.0),  # W/(m·K): aerogel ~0.02 … silver ~430
    "density": (1.0, 25000.0),  # kg/m^3: light foams … osmium ~22600
    "specific_heat": (100.0, 5000.0),  # J/(kg·K): heavy metals ~130 … light solids
}
_MATERIAL_UNITS: dict[str, str] = {
    "conductivity": "W/(m·K)",
    "density": "kg/m^3",
    "specific_heat": "J/(kg·K)",
}
_MATERIAL_LABELS: dict[str, str] = {
    "conductivity": "conductivity",
    "density": "density",
    "specific_heat": "specific heat",
}
_MATERIAL_EXTREME_FACTOR = 10.0  # >10x outside the typical band ⇒ almost surely a unit error


# backward_euler (the only integrator) is unconditionally *stable*, so the cell
# Fourier number Fo = α·dt/h² is not a CFL/stability bound here — it is a temporal
# ACCURACY gauge (Fo≫1 ⇒ each step diffuses across many cells ⇒ the transient path
# is smeared, though the final steady state is unaffected). A second, independent
# gauge catches the opposite mistake: t_end/dt steps blowing up the runtime.
_FO_SUGGEST = 25.0  # Fo above this: transient getting coarse in time
_FO_WARN = 200.0  # Fo above this: transient essentially unresolved (~14 cells/step)
_FO_TARGET = 10.0  # target Fo when proposing a corrected dt
_NSTEPS_SUGGEST = 50_000  # long run
_NSTEPS_WARN = 500_000  # very long run; dt is likely far too small


# A moving gaussian hotspot deposits a blob of width σ each step. If its center travels
# ≫ σ per step the deposits stop overlapping and the trail beads/aliases (gaps between
# blobs) instead of sweeping smoothly. Metric: displacement per step over σ.
_MOVE_RATIO_SUGGEST = 1.0  # ≤ 1σ per step: smooth trail
_MOVE_RATIO_WARN = 3.0  # > 3σ per step: deposits beaded / path aliased
_MOVE_RATIO_TARGET = 0.5  # target σ-fraction per step when proposing a corrected dt

# A hard-edged rectangular surface slit is easier to miss than a smooth Gaussian.
# Resolve its narrow dimension spatially and limit scan displacement per step.
_SLIT_MIN_CELLS = 3.0
_SLIT_TARGET_CELLS = 5.0
_SLIT_MOVE_SUGGEST = 1.0 / 3.0
_SLIT_MOVE_WARN = 1.0
_SLIT_MOVE_TARGET = 0.25


# A small material inclusion (gmsh region box) needs enough cells across its smallest
# side, or the mesh barely captures it (geometry + interior field unreliable).
_REGION_MIN_CELLS = 2.0  # below this many cells across the smallest inclusion side → warning
_REGION_TARGET_CELLS = 4.0  # aim for this many; suggestion below it


@dataclass(frozen=True)
class SanityIssue:
    """One quantitative domain warning/suggestion tied back to a DSL field."""

    level: Severity
    code: str
    field: str
    message: str
    metric: str
    value: Any
    threshold: str
    suggestion: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        d = {
            "level": self.level,
            "code": self.code,
            "field": self.field,
            "message": self.message,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
        }
        if self.suggestion is not None:
            d["suggestion"] = self.suggestion
        return d


@dataclass(frozen=True)
class SanityReport:
    issues: list[SanityIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    @property
    def warnings(self) -> list[SanityIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def suggestions(self) -> list[SanityIssue]:
        return [i for i in self.issues if i.level == "suggestion"]

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "issues": [i.as_dict() for i in self.issues]}


def sanity_check(dsl: HeatDSL) -> SanityReport:
    """Run all currently implemented quantitative DSL sanity checks."""
    issues: list[SanityIssue] = []
    issues.extend(check_mesh_anisotropy(dsl))
    issues.extend(check_gaussian_source_resolution(dsl))
    issues.extend(check_slit_surface_resolution(dsl))
    issues.extend(check_material_range(dsl))
    issues.extend(check_transient_time_step(dsl))
    issues.extend(check_piecewise_time_sampling(dsl))
    issues.extend(check_moving_source_step(dsl))
    issues.extend(check_moving_slit_step(dsl))
    issues.extend(check_region_resolution(dsl))
    return SanityReport(issues=issues)


def check_mesh_anisotropy(
    dsl: HeatDSL,
    *,
    preferred_aspect: float = 5.0,
    warning_aspect: float = 10.0,
    solver_risk_aspect: float = 8.0,
    target_aspect: float = 5.0,
    min_solver_iterations: int = 1000,
) -> list[SanityIssue]:
    """Check whether per-axis cell sizes are strongly stretched.

    This is a mesh-quality check, not a material-anisotropy check: the current
    DSL has scalar conductivity, so the risk comes from stretched Cartesian/gmsh
    density hints.  Uniform refinement preserves the aspect ratio, so the metric
    uses the base per-axis cell sizes implied by ``mesh.resolution``.
    """
    cell_sizes = _cell_sizes(dsl)
    h_min = min(cell_sizes)
    h_max = max(cell_sizes)
    aspect = h_max / h_min
    if aspect <= preferred_aspect:
        return []

    value = _anisotropy_value(dsl, cell_sizes, aspect)
    suggested_resolution = _suggest_anisotropic_resolution(dsl, target_aspect)
    level: Severity = "warning" if aspect >= warning_aspect else "suggestion"

    issues = [
        SanityIssue(
            level=level,
            code="mesh_anisotropy_high",
            field="domain.mesh.resolution",
            message=(
                "Mesh cell sizes are strongly anisotropic; stretched cells can "
                "increase discretization error and make the linear system harder to solve."
            ),
            metric="max(cell_size) / min(cell_size)",
            value=value,
            threshold=f"<= {preferred_aspect:g} preferred; warning >= {warning_aspect:g}",
            suggestion={
                "field": "domain.mesh.resolution",
                "value": suggested_resolution,
                "reason": (
                    f"increase resolution along coarse axes to target aspect <= {target_aspect:g} "
                    "without coarsening existing axes"
                ),
            },
        )
    ]

    solver = dsl.numerics.solver
    solver_needs_help = (
        aspect >= solver_risk_aspect
        and (solver.preconditioner == "none" or solver.max_iter < min_solver_iterations)
    )
    if solver_needs_help:
        suggested_solver = solver.model_dump()
        if solver.preconditioner == "none":
            suggested_solver["preconditioner"] = "jacobi"
        if solver.max_iter < min_solver_iterations:
            suggested_solver["max_iter"] = min_solver_iterations
        issues.append(
            SanityIssue(
                level="warning",
                code="anisotropic_mesh_solver_risk",
                field="numerics.solver",
                message=(
                    "The mesh is highly stretched while the linear solver setup is weak; "
                    "the solve may stall or hit the iteration limit."
                ),
                metric="mesh aspect ratio + solver configuration",
                value={
                    **value,
                    "solver": solver.model_dump(),
                },
                threshold=(
                    f"aspect < {solver_risk_aspect:g}, or use a preconditioner and "
                    f"max_iter >= {min_solver_iterations}"
                ),
                suggestion={
                    "field": "numerics.solver",
                    "value": suggested_solver,
                    "reason": (
                        "use Jacobi preconditioning and a sufficient iteration budget before "
                        "changing the Krylov method"
                    ),
                },
            )
        )

    return issues


def check_gaussian_source_resolution(
    dsl: HeatDSL,
    *,
    min_cells_per_sigma: float = 3.0,
    target_cells_per_sigma: float = 5.0,
) -> list[SanityIssue]:
    """Check whether the mesh resolves an isotropic Gaussian heat source.

    For a Cartesian mesh, ``cell_sizes`` are exact.  For the gmsh backend they are
    treated as the intended density implied by ``domain.mesh.resolution``.  The
    reported metric uses the coarsest axis:

        cells_per_sigma = sigma / max(cell_size_i)

    so anisotropic meshes are judged by the direction most likely to smear the
    hotspot.
    """
    src = dsl.physics.source
    if not isinstance(src, GaussianSource):
        return []

    cell_sizes = _cell_sizes(dsl)
    h_worst = max(cell_sizes)
    cells_per_sigma = src.sigma / h_worst
    value = {
        "cells_per_sigma": round(cells_per_sigma, 6),
        "sigma": src.sigma,
        "cell_sizes": [round(h, 12) for h in cell_sizes],
    }

    issues: list[SanityIssue] = []
    if cells_per_sigma < min_cells_per_sigma:
        issues.append(
            SanityIssue(
                level="warning",
                code="gaussian_underresolved",
                field="physics.source.sigma",
                message=(
                    "Gaussian heat source is under-resolved by the mesh; "
                    "the hotspot may be smeared or peak temperature underestimated."
                ),
                metric="sigma / max(cell_size)",
                value=value,
                threshold=f">= {min_cells_per_sigma:g}",
                suggestion={
                    "field": "domain.mesh.resolution",
                    "value": _suggest_resolution(dsl, target_cells_per_sigma),
                    "reason": (
                        f"use at least {target_cells_per_sigma:g} cells per sigma "
                        "on every axis"
                    ),
                },
            )
        )
        return issues

    if cells_per_sigma < target_cells_per_sigma:
        issues.append(
            SanityIssue(
                level="suggestion",
                code="gaussian_resolution_margin",
                field="domain.mesh.resolution",
                message=(
                    "Gaussian heat source is resolved enough to run, but a finer mesh "
                    "would give a more reliable hotspot peak."
                ),
                metric="sigma / max(cell_size)",
                value=value,
                threshold=f">= {target_cells_per_sigma:g} preferred",
                suggestion={
                    "field": "domain.mesh.resolution",
                    "value": _suggest_resolution(dsl, target_cells_per_sigma),
                    "reason": (
                        f"target {target_cells_per_sigma:g} cells per sigma "
                        "on every axis"
                    ),
                },
            )
        )

    return issues


def check_slit_surface_resolution(
    dsl: HeatDSL,
    *,
    min_cells: float = _SLIT_MIN_CELLS,
    target_cells: float = _SLIT_TARGET_CELLS,
) -> list[SanityIssue]:
    """Check that each hard-edged surface slit is resolved across its narrow width."""
    if not dsl.physics.surface_sources:
        return []
    cell_sizes = _cell_sizes(dsl)
    issues: list[SanityIssue] = []
    for i, src in enumerate(dsl.physics.surface_sources):
        axes = FACE_TANGENT_AXES[3][src.face]
        tangent_h = [cell_sizes[a] for a in axes]
        feature_scale = (
            min(src.width, 2.0 * src.edge_smoothing)
            if src.edge_smoothing > 0.0
            else src.width
        )
        cells = feature_scale / max(tangent_h)
        if cells >= target_cells:
            continue
        level: Severity = "warning" if cells < min_cells else "suggestion"
        code = "slit_surface_underresolved" if level == "warning" else "slit_surface_resolution_margin"
        issues.append(
            SanityIssue(
                level=level,
                code=code,
                field=f"physics.surface_sources.{i}.width",
                message=(
                    f"Surface slit {i} has only {cells:.2f} cells across its smallest "
                    f"{feature_scale:g} m width/edge scale; the moving flux may be missed by "
                    "boundary quadrature or "
                    "produce a mesh-dependent peak temperature."
                ),
                metric="slit_width / max(tangent_cell_size)",
                value={
                    "cells_across_width": round(cells, 6),
                    "width": src.width,
                    "edge_smoothing": src.edge_smoothing,
                    "feature_scale": feature_scale,
                    "tangent_cell_sizes": [round(h, 12) for h in tangent_h],
                },
                threshold=f">= {min_cells:g}; {target_cells:g} preferred",
                suggestion={
                    "field": "domain.mesh.resolution",
                    "value": _suggest_slit_resolution(
                        dsl, src, target_cells, feature_scale=feature_scale
                    ),
                    "reason": (
                        f"target at least {target_cells:g} cells across the slit width/edge scale"
                    ),
                },
            )
        )
    return issues


def check_material_range(
    dsl: HeatDSL, *, extreme_factor: float = _MATERIAL_EXTREME_FACTOR
) -> list[SanityIssue]:
    """Flag material properties that fall outside typical solid ranges.

    This is a *unit-error* tripwire, not a physical bound.  ``schema.py`` already
    guarantees the values are positive; this catches the magnitude mistakes it
    cannot — e.g. a conductivity of 50000 W/(m·K) (100x above any real solid,
    almost certainly a unit slip).  We deliberately do **not** propose a replacement
    value: the correct property is the user's domain knowledge, not derivable here.

    Severity is two-tier: mildly outside the band → ``suggestion`` (possibly an
    exotic-but-valid material, don't disturb the repair loop); more than
    ``extreme_factor`` outside → ``warning`` (rescale-a-unit-error territory).
    """
    issues: list[SanityIssue] = []
    for prefix, tag, mat in _materials(dsl):
        for prop, (lo, hi) in _MATERIAL_RANGES.items():
            property_value = getattr(mat, prop, None)
            if property_value is None:
                continue
            lower, upper = _material_property_bounds(dsl, property_value)
            if lo <= lower and upper <= hi:
                continue

            if upper / hi >= lo / lower:
                value, factor, direction = upper, upper / hi, "above"
            else:
                value, factor, direction = lower, lo / lower, "below"
            level: Severity = "warning" if factor > extreme_factor else "suggestion"

            unit = _MATERIAL_UNITS[prop]
            label = _MATERIAL_LABELS[prop]
            observed = f"is {value:g} {unit}"
            evidence = {
                "property": prop,
                "value": value,
                "unit": unit,
                "typical_range": [lo, hi],
                "factor_outside": round(factor, 3),
                "direction": direction,
            }
            if isinstance(property_value, FieldExpression):
                bound = "upper" if direction == "above" else "lower"
                observed = f"has a conservative {bound} bound of {value:g} {unit}"
                evidence["spatial_bounds"] = [lower, upper]
            issues.append(
                SanityIssue(
                    level=level,
                    code="material_out_of_range",
                    field=f"{prefix}.{prop}",
                    message=(
                        f"{label.capitalize()}{tag} {observed}, about {factor:.0f}x "
                        f"{direction} the typical solid range {lo:g}–{hi:g} {unit}; "
                        "check for a unit error."
                    ),
                    metric=f"{prop} vs typical solid range",
                    value=evidence,
                    threshold=(
                        f"{lo:g}–{hi:g} {unit} for typical solids; "
                        f"warning if > {extreme_factor:g}x outside"
                    ),
                )
            )
    return issues


def check_transient_time_step(
    dsl: HeatDSL,
    *,
    fo_suggest: float = _FO_SUGGEST,
    fo_warn: float = _FO_WARN,
    fo_target: float = _FO_TARGET,
    nsteps_suggest: int = _NSTEPS_SUGGEST,
    nsteps_warn: int = _NSTEPS_WARN,
) -> list[SanityIssue]:
    """Check the transient time step for temporal accuracy and for cost.

    backward_euler is unconditionally *stable*, so this is **not** a CFL/stability
    bound; it catches the two mistakes an implicit scheme still makes silently:

    * ``dt`` too large — the cell Fourier number ``Fo = α·dt/h²`` ≫ 1, so each step
      diffuses heat across many cells and the transient path is smeared (the final
      steady state stays correct — only the time history is wrong);
    * ``dt`` too small — ``t_end/dt`` steps explode and the run is needlessly slow.

    ``α = k/(ρc)`` uses a conservative upper bound across all materials and ``h`` at the
    smallest cell — the worst (largest-Fo) corner — so the accuracy gauge is
    conservative. Unlike the material check, a concrete ``dt`` can be proposed
    (target Fo → dt); the proposal also reports the resulting step count, since
    shrinking dt for accuracy trades against cost.
    """
    if dsl.problem.type != "transient_heat" or dsl.numerics.time is None:
        return []
    alpha = _max_thermal_diffusivity(dsl)
    if alpha is None:
        return []  # ρc unavailable; schema guarantees it for transient, but stay defensive

    dt = dsl.numerics.time.dt
    t_end = dsl.numerics.time.t_end
    h_min = min(_cell_sizes(dsl))
    fo = alpha * dt / (h_min * h_min)
    n_steps = ceil(t_end / dt)

    issues: list[SanityIssue] = []

    if fo > fo_suggest:
        dt_target = fo_target * h_min * h_min / alpha
        issues.append(
            SanityIssue(
                level="warning" if fo > fo_warn else "suggestion",
                code="time_step_underresolved",
                field="numerics.time.dt",
                message=(
                    f"Time step is large for this mesh: cell Fourier number "
                    f"Fo = α·dt/h² = {fo:.1f} (α={alpha:.3g} m²/s, dt={dt:g} s, "
                    f"h_min={h_min:g} m). backward_euler stays stable, but the transient "
                    "is under-resolved in time (the final steady state is unaffected)."
                ),
                metric="Fo = alpha * dt / h_min^2",
                value={
                    "fourier_number": round(fo, 6),
                    "alpha": alpha,
                    "dt": dt,
                    "h_min": h_min,
                    "n_steps": n_steps,
                },
                threshold=f"Fo <= {fo_suggest:g} preferred; warning if > {fo_warn:g}",
                suggestion={
                    "field": "numerics.time.dt",
                    "value": dt_target,
                    "reason": (
                        f"target Fo ~ {fo_target:g} (about {ceil(t_end / dt_target)} steps "
                        f"over t_end={t_end:g} s) for a time-accurate transient"
                    ),
                },
            )
        )

    if n_steps > nsteps_suggest:
        issues.append(
            SanityIssue(
                level="warning" if n_steps > nsteps_warn else "suggestion",
                code="time_steps_excessive",
                field="numerics.time.dt",
                message=(
                    f"t_end/dt = {n_steps} time steps (t_end={t_end:g} s, dt={dt:g} s); "
                    "the run may be very slow. If the transient is over-resolved (Fo≪1), "
                    "a larger dt or shorter t_end would cut the cost."
                ),
                metric="n_steps = t_end / dt",
                value={
                    "n_steps": n_steps,
                    "t_end": t_end,
                    "dt": dt,
                    "fourier_number": round(fo, 6),
                },
                threshold=f"<= {nsteps_suggest} preferred; warning if > {nsteps_warn}",
            )
        )

    return issues


def check_piecewise_time_sampling(dsl: HeatDSL) -> list[SanityIssue]:
    """Warn when the fixed time grid skips a whole explicitly prescribed segment."""
    time = dsl.numerics.time
    if dsl.problem.type != "transient_heat" or time is None:
        return []
    pieces = [("physics.source", dsl.physics.source, 1)]
    pieces.extend((f"physics.boundary.{face}.temperature", bc.temperature, 0)
                  for face, bc in dsl.physics.boundary.items() if isinstance(bc, DirichletBC))
    steps = int(time.t_end / time.dt + 0.5)
    solved_end = steps * time.dt
    issues = []
    for field, value, first_sample in pieces:
        if not isinstance(value, PiecewiseExpression):
            continue
        for branch in value.branches:
            if branch.t_start >= solved_end:
                continue
            # Test neighboring steps with the same multiplication as the renderer.
            left_step = int(branch.t_start / time.dt)
            sampled = any(branch.t_start <= n * time.dt < branch.t_end
                          for n in range(max(first_sample, left_step), min(steps, left_step + 1) + 1))
            if sampled:
                continue
            interval = f"[{branch.t_start:g}, {branch.t_end:g}) s"
            issues.append(SanityIssue(
                level="warning", code="piecewise_branch_unsampled", field="numerics.time.dt",
                message=f"{field}: no evaluation time falls in {interval} with dt={time.dt:g} s.",
                metric="time grid intersects the branch",
                value={"path": field, "t_start": branch.t_start, "t_end": branch.t_end, "dt": time.dt},
                threshold="at least one evaluation time per active branch",
            ))
    return issues


def check_moving_source_step(
    dsl: HeatDSL,
    *,
    ratio_suggest: float = _MOVE_RATIO_SUGGEST,
    ratio_warn: float = _MOVE_RATIO_WARN,
    ratio_target: float = _MOVE_RATIO_TARGET,
) -> list[SanityIssue]:
    """Check that a moving gaussian source does not jump too far per time step.

    A hotspot given a ``velocity`` (or a ``path``) deposits a gaussian of width σ each
    step. If its center moves ≫ σ per step, consecutive deposits no longer overlap and
    the heat trail beads / aliases instead of sweeping continuously. The metric is the
    per-step displacement in units of σ; the worst (fastest) path segment is used, so a
    varying-speed path is judged where beading is worst.

    Transient + moving gaussian only. Like the time-step check, a concrete ``dt`` can be
    proposed (target σ-fraction per step → dt); the fix is to shrink dt, not σ (σ is the
    user's physical width).
    """
    if dsl.problem.type != "transient_heat" or dsl.numerics.time is None:
        return []
    src = dsl.physics.source
    if not isinstance(src, GaussianSource):
        return []
    speed = _max_source_speed(src)
    if speed is None or speed <= 0.0:
        return []  # static hotspot: nothing to resolve in time

    dt = dsl.numerics.time.dt
    t_end = dsl.numerics.time.t_end
    sigma = src.sigma
    displacement = speed * dt
    ratio = displacement / sigma
    if ratio <= ratio_suggest:
        return []

    dt_target = ratio_target * sigma / speed
    return [
        SanityIssue(
            level="warning" if ratio > ratio_warn else "suggestion",
            code="moving_source_understepped",
            field="numerics.time.dt",
            message=(
                f"Moving heat source jumps {displacement:g} m per step ≈ {ratio:.1f}σ "
                f"(σ={sigma:g} m, speed={speed:g} m/s, dt={dt:g} s); the hotspot trail is "
                "under-resolved in time and will bead / alias instead of sweeping smoothly."
            ),
            metric="speed * dt / sigma",
            value={
                "displacement_per_step": displacement,
                "sigma": sigma,
                "speed": speed,
                "dt": dt,
                "ratio_sigma": round(ratio, 6),
            },
            threshold=f"<= {ratio_suggest:g}σ/step preferred; warning if > {ratio_warn:g}σ",
            suggestion={
                "field": "numerics.time.dt",
                "value": dt_target,
                "reason": (
                    f"target ~{ratio_target:g}σ per step (about {ceil(t_end / dt_target)} steps "
                    f"over t_end={t_end:g} s) for a smooth hotspot trail"
                ),
            },
        )
    ]


def _max_source_speed(src: GaussianSource) -> float | None:
    """Peak center speed (m/s) of a moving gaussian source, or None if it is static.

    ``velocity`` is constant; a ``path`` is piecewise-linear, so the fastest segment
    (max ``segment length / segment duration``) is returned.
    """
    if src.velocity is not None and any(v != 0.0 for v in src.velocity):
        return sqrt(sum(v * v for v in src.velocity))
    if src.path is not None:
        speeds = []
        for a, b in zip(src.path, src.path[1:]):
            span = b.t - a.t
            if span > 0.0:
                dist = sqrt(sum((bi - ai) ** 2 for ai, bi in zip(a.point, b.point)))
                speeds.append(dist / span)
        return max(speeds) if speeds else None
    return None


def check_moving_slit_step(
    dsl: HeatDSL,
    *,
    ratio_suggest: float = _SLIT_MOVE_SUGGEST,
    ratio_warn: float = _SLIT_MOVE_WARN,
    ratio_target: float = _SLIT_MOVE_TARGET,
) -> list[SanityIssue]:
    """Limit a moving slit to a fraction of its narrow width per time step."""
    if dsl.problem.type != "transient_heat" or dsl.numerics.time is None:
        return []
    dt = dsl.numerics.time.dt
    t_end = dsl.numerics.time.t_end
    issues: list[SanityIssue] = []
    for i, src in enumerate(dsl.physics.surface_sources):
        speed = sqrt(sum(v * v for v in src.velocity))
        if speed <= 0.0:
            continue
        displacement = speed * dt
        ratio = displacement / src.width
        if ratio <= ratio_suggest:
            continue
        dt_target = ratio_target * src.width / speed
        issues.append(
            SanityIssue(
                level="warning" if ratio > ratio_warn else "suggestion",
                code="moving_slit_understepped",
                field="numerics.time.dt",
                message=(
                    f"Moving surface slit {i} advances {displacement:g} m per step, "
                    f"{ratio:.2f} times its {src.width:g} m width; the swept heat track "
                    "is under-resolved in time."
                ),
                metric="speed * dt / slit_width",
                value={
                    "displacement_per_step": displacement,
                    "width": src.width,
                    "speed": speed,
                    "dt": dt,
                    "ratio_width": round(ratio, 6),
                },
                threshold=f"<= {ratio_suggest:g} width/step preferred; warning if > {ratio_warn:g}",
                suggestion={
                    "field": "numerics.time.dt",
                    "value": dt_target,
                    "reason": (
                        f"target {ratio_target:g} slit widths per step (about "
                        f"{ceil(t_end / dt_target)} steps over t_end={t_end:g} s)"
                    ),
                },
            )
        )
    return issues


def check_region_resolution(
    dsl: HeatDSL,
    *,
    min_cells: float = _REGION_MIN_CELLS,
    target_cells: float = _REGION_TARGET_CELLS,
) -> list[SanityIssue]:
    """Check that small material inclusions are resolved by enough mesh cells.

    Multi-material problems (gmsh backend) place inclusion ``box`` blocks inside a matrix.
    If the mesh is coarse relative to an inclusion's smallest side, the block is barely
    meshed and its geometry / interior field are unreliable. Metric: cells across the
    smallest box side. Only regions with a ``box`` are checked — a box-less background
    region fills the domain and is always resolved. The fix refines the mesh, never the
    box (the box is the user's geometry).
    """
    regions = dsl.physics.regions
    if not regions:
        return []
    cell_sizes = _cell_sizes(dsl)
    dim = dsl.domain.dim

    worst_i: int | None = None
    worst_cells: float | None = None
    for i, r in enumerate(regions):
        if r.box is None:
            continue
        extents = [abs(r.box[dim + k] - r.box[k]) for k in range(dim)]
        cells = min(extents[k] / cell_sizes[k] for k in range(dim))
        if worst_cells is None or cells < worst_cells:
            worst_cells, worst_i = cells, i

    if worst_cells is None or worst_cells >= target_cells:
        return []

    worst = regions[worst_i]
    return [
        SanityIssue(
            level="warning" if worst_cells < min_cells else "suggestion",
            code="region_underresolved",
            field=f"physics.regions.{worst_i}.box",
            message=(
                f"Inclusion '{worst.name}' spans only {worst_cells:.1f} cells across its "
                "smallest side; the mesh barely resolves it, so its shape and interior "
                "field are unreliable. Refine the mesh (do not enlarge the block)."
            ),
            metric="min(box_extent_i / cell_size_i) over inclusion axes",
            value={
                "region": worst.name,
                "cells_across": round(worst_cells, 6),
                "cell_sizes": [round(h, 12) for h in cell_sizes],
                "resolution": list(dsl.domain.mesh.resolution),
            },
            threshold=f">= {target_cells:g} cells preferred; warning if < {min_cells:g}",
            suggestion={
                "field": "domain.mesh.resolution",
                "value": _suggest_region_resolution(dsl, target_cells),
                "reason": (
                    f"use at least {target_cells:g} cells across the smallest inclusion "
                    "on every axis"
                ),
            },
        )
    ]


def _suggest_region_resolution(dsl: HeatDSL, target_cells: float) -> list[int]:
    dom = dsl.domain
    dim = dom.dim
    suggested = list(dom.mesh.resolution)
    for r in dsl.physics.regions:
        if r.box is None:
            continue
        for k in range(dim):
            extent = abs(r.box[dim + k] - r.box[k])
            if extent > 0:
                need = ceil(dom.size[k] * target_cells / extent)
                suggested[k] = max(suggested[k], int(need))
    return suggested


def _material_property_bounds(dsl: HeatDSL, value: float | FieldExpression) -> tuple[float, float]:
    if isinstance(value, FieldExpression):
        return value.bounds(dsl.domain.origin, dsl.domain.size)
    return value, value


def _max_thermal_diffusivity(dsl: HeatDSL) -> float | None:
    """Upper bound on thermal diffusivity α = k/(ρc), or None if ρc is unavailable."""
    alphas = []
    for _prefix, _tag, mat in _materials(dsl):
        k = getattr(mat, "conductivity", None)
        rho = getattr(mat, "density", None)
        c = getattr(mat, "specific_heat", None)
        if k and rho and c:
            _, k_upper = _material_property_bounds(dsl, k)
            alphas.append(k_upper / (rho * c))
    return max(alphas) if alphas else None


def _materials(dsl: HeatDSL) -> list[tuple[str, str, Any]]:
    """(field_prefix, message_tag, material_obj) for every material in the DSL.

    Multi-material problems carry properties per region; single-material problems
    carry one ``physics.material``.
    """
    if dsl.physics.regions:
        return [
            (f"physics.regions.{i}", f" (region '{r.name}')", r)
            for i, r in enumerate(dsl.physics.regions)
        ]
    return [("physics.material", "", dsl.physics.material)]


def _cell_sizes(dsl: HeatDSL) -> list[float]:
    dom = dsl.domain
    return [dom.size[i] / dom.mesh.resolution[i] for i in range(dom.dim)]


def _axis_names(dim: int) -> list[str]:
    return ["x", "y", "z"][:dim]


def _extreme_axes(cell_sizes: list[float], target: float) -> list[str]:
    names = _axis_names(len(cell_sizes))
    tol = max(1e-12, abs(target) * 1e-9)
    return [name for name, h in zip(names, cell_sizes) if abs(h - target) <= tol]


def _anisotropy_value(
    dsl: HeatDSL, cell_sizes: list[float], aspect: float
) -> dict[str, Any]:
    h_min = min(cell_sizes)
    h_max = max(cell_sizes)
    return {
        "aspect_ratio": round(aspect, 6),
        "cell_sizes": [round(h, 12) for h in cell_sizes],
        "resolution": list(dsl.domain.mesh.resolution),
        "coarsest_axes": _extreme_axes(cell_sizes, h_max),
        "finest_axes": _extreme_axes(cell_sizes, h_min),
    }


def _suggest_anisotropic_resolution(dsl: HeatDSL, target_aspect: float) -> list[int]:
    dom = dsl.domain
    current = dom.mesh.resolution
    cell_sizes = _cell_sizes(dsl)
    h_min = min(cell_sizes)
    h_max_allowed = target_aspect * h_min
    suggested: list[int] = []
    for i in range(dom.dim):
        need = ceil(dom.size[i] / h_max_allowed)
        suggested.append(max(current[i], int(need)))
    return suggested


def _suggest_resolution(dsl: HeatDSL, cells_per_sigma: float) -> list[int]:
    dom = dsl.domain
    src = dsl.physics.source
    assert isinstance(src, GaussianSource)
    current = dom.mesh.resolution
    suggested: list[int] = []
    for i in range(dom.dim):
        need = ceil(dom.size[i] * cells_per_sigma / src.sigma)
        suggested.append(max(current[i], int(need)))
    return suggested


def _suggest_slit_resolution(
    dsl: HeatDSL,
    src: SlitSurfaceSource,
    cells_across_width: float,
    *,
    feature_scale: float | None = None,
) -> list[int]:
    current = list(dsl.domain.mesh.resolution)
    scale = feature_scale or src.width
    for axis in FACE_TANGENT_AXES[3][src.face]:
        need = ceil(dsl.domain.size[axis] * cells_across_width / scale)
        current[axis] = max(current[axis], int(need))
    return current


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m agent_mfem.dsl.sanity input.json", file=sys.stderr)
        return 2
    dsl = HeatDSL.from_dict(json.loads(Path(argv[0]).read_text()))
    print(json.dumps(sanity_check(dsl).as_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
