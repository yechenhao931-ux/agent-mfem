"""Tier-D repairs: adopt the value the detector already computed.

Every `dsl/sanity.py` check except `material_out_of_range` reports the corrected
value in `SanityIssue.suggestion.value` (R1 withholds one on purpose — the right
material property is the user's knowledge, not something to guess). Tier D simply
adopts those values: no LLM, no cost, fully reproducible.

The piece that was missing is **conflict merging**. Several checks legitimately
target the same field and must be reconciled *before* they are applied together:

- `numerics.time.dt` — proposed by both R2 (cell Fourier number) and R3 (moving
  source step). Both are lower bounds on time resolution, so the **stricter
  (smaller) dt wins**.
- `domain.mesh.resolution` — proposed by the anisotropy, Gaussian and inclusion
  checks. Each is already a "refine only, never coarsen" suggestion, so they
  combine **per-axis by max**.
- `numerics.solver` — merged field-wise: stronger preconditioner, larger budget.

Applying an unmerged list would let the last writer win and silently undo a
stricter sibling.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Iterable

from pydantic import ValidationError

from agent_mfem.dsl.sanity import SanityReport
from agent_mfem.dsl.schema import HeatDSL
from agent_mfem.repair.policy import RepairProposal

# Levels that justify an automatic pre-run repair. "suggestion" is advisory only
# and deliberately does not trigger the loop (matches the flow's existing routing).
ACTIONABLE_LEVELS = ("warning", "error")

_PRECOND_RANK = {"none": 0, "jacobi": 1}


def _merge_dt(values: list[Any]) -> float:
    """Stricter (smaller) time step wins: R2 and R3 are both upper bounds on dt."""
    return min(float(v) for v in values)


def _merge_resolution(values: list[Any]) -> list[int]:
    """Per-axis max: every resolution suggestion is refine-only, so take the finest."""
    return [max(int(v[i]) for v in values) for i in range(len(values[0]))]


def _merge_solver(values: list[Any]) -> dict[str, Any]:
    """Field-wise merge: strongest preconditioner, largest iteration budget."""
    out = dict(values[0])
    for v in values[1:]:
        if _PRECOND_RANK.get(v.get("preconditioner"), 0) > _PRECOND_RANK.get(
            out.get("preconditioner"), 0
        ):
            out["preconditioner"] = v["preconditioner"]
        if v.get("max_iter", 0) > out.get("max_iter", 0):
            out["max_iter"] = v["max_iter"]
    return out


_MERGERS: dict[str, Callable[[list[Any]], Any]] = {
    "numerics.time.dt": _merge_dt,
    "domain.mesh.resolution": _merge_resolution,
    "numerics.solver": _merge_solver,
}


def _reconcile(field: str, values: list[Any]) -> Any | None:
    """Collapse competing suggestions for one field, or None if irreconcilable."""
    if len(values) == 1:
        return values[0]
    merger = _MERGERS.get(field)
    if merger is not None:
        return merger(values)
    first = values[0]
    # No merge rule: identical proposals are still safe to apply; genuine
    # disagreement is left to the LLM tier rather than picking arbitrarily.
    return first if all(v == first for v in values[1:]) else None


def propose_sanity_patch(
    report: SanityReport, *, levels: Iterable[str] = ACTIONABLE_LEVELS
) -> RepairProposal | None:
    """Build one merged tier-D patch from a sanity report.

    Returns None when no actionable issue carries a concrete value — that is the
    signal to fall through to the LLM tier (e.g. an R1 unit error on its own).
    """
    levels = tuple(levels)
    by_field: dict[str, list[Any]] = {}
    codes: dict[str, list[str]] = {}

    for issue in report.issues:
        if issue.level not in levels:
            continue
        suggestion = issue.suggestion
        if not suggestion or suggestion.get("value") is None:
            continue  # R1 and friends: flagged on purpose, nothing to adopt
        field = suggestion.get("field") or issue.field
        by_field.setdefault(field, []).append(suggestion["value"])
        codes.setdefault(field, []).append(issue.code)

    changes: list[tuple[str, Any]] = []
    notes: list[str] = []
    for field, values in by_field.items():
        merged = _reconcile(field, values)
        if merged is None:
            continue  # conflicting proposals with no merge rule → leave to LLM
        changes.append((field, merged))
        seen = ",".join(dict.fromkeys(codes[field]))
        note = f"{field}={merged} ({seen}"
        notes.append(note + (f", 合并 {len(values)} 条建议)" if len(values) > 1 else ")"))

    if not changes:
        return None
    return RepairProposal(
        tier="D",
        changes=changes,
        rationale="确定性采纳 sanity 检查算出的建议值: " + "; ".join(notes),
    )


def unresolved_sanity_issues(
    report: SanityReport, *, levels: Iterable[str] = ACTIONABLE_LEVELS
) -> list[Any]:
    """Actionable issues tier D cannot fix (no suggested value) — the LLM's job."""
    levels = tuple(levels)
    return [
        i
        for i in report.issues
        if i.level in levels and (not i.suggestion or i.suggestion.get("value") is None)
    ]


# ---------------------------------------------------------------------------
# L0: schema violations
# ---------------------------------------------------------------------------

# Only three schema violations have a *unique* correct fix. The rest either need
# a physical quantity only the user knows (a conductivity, a boundary temperature,
# a time span) or a semantic judgement about geometry — guessing those would be
# inventing physics, so they are left to tiers U and L respectively.

_ELEMENT_FOR_DIM: dict[tuple[int, str], str] = {
    # Keep the structured/simplex family, switch the dimension.
    (2, "hex"): "quad", (2, "tet"): "tri",
    (3, "quad"): "hex", (3, "tri"): "tet",
}
_SHAPE_FOR_DIM = {2: "rectangle", 3: "box"}


def _dim_is_trustworthy(raw: dict) -> int | None:
    """`domain.dim`, but only when the geometry agrees with it.

    If `dim=3` while `size` has two entries, we cannot tell whether the dimension
    or the array is the typo — that ambiguity belongs to the user, not to a guess.
    """
    domain = raw.get("domain") or {}
    dim = domain.get("dim")
    size = domain.get("size")
    if dim in (2, 3) and isinstance(size, list) and len(size) == dim:
        return dim
    return None


def _transient_ready(raw: dict) -> bool:
    """Whether flipping to transient_heat would satisfy the schema on its own."""
    physics = raw.get("physics") or {}
    numerics = raw.get("numerics") or {}
    time = numerics.get("time") or {}
    if not (time.get("t_end") and time.get("dt")):
        return False
    if physics.get("initial_temperature") is None:
        return False
    holders = physics.get("regions") or [physics.get("material") or {}]
    return all(h.get("density") and h.get("specific_heat") for h in holders)


def _is_moving_gaussian(raw: dict) -> bool:
    source = (raw.get("physics") or {}).get("source") or {}
    if source.get("type") != "gaussian":
        return False
    if source.get("path"):
        return True
    velocity = source.get("velocity") or []
    return any(v != 0.0 for v in velocity)


def _has_time_dependent_surface_source(raw: dict) -> bool:
    sources = (raw.get("physics") or {}).get("surface_sources") or []
    for source in sources:
        velocity = source.get("velocity") or []
        if any(v != 0.0 for v in velocity) or source.get("active_time") is not None:
            return True
    return False


def propose_schema_patch(raw: dict) -> RepairProposal | None:
    """Deterministic (tier D) fixes for a DSL dict that failed `from_dict`.

    Operates on the raw dict rather than parsing the ValidationError, so it does
    not depend on pydantic's message formatting. Returns None when nothing is
    uniquely fixable — the signal to fall through to the LLM or the user.
    """
    dim = _dim_is_trustworthy(raw)
    if dim is None:
        return None

    domain = raw.get("domain") or {}
    mesh = domain.get("mesh") or {}
    changes: list[tuple[str, Any]] = []
    notes: list[str] = []

    shape = domain.get("shape")
    if shape is not None and shape != _SHAPE_FOR_DIM[dim]:
        changes.append(("domain.shape", _SHAPE_FOR_DIM[dim]))
        notes.append(f"shape {shape}→{_SHAPE_FOR_DIM[dim]} (dim={dim})")

    element = mesh.get("element")
    fixed_element = _ELEMENT_FOR_DIM.get((dim, element))
    if fixed_element:
        changes.append(("domain.mesh.element", fixed_element))
        notes.append(f"element {element}→{fixed_element} (dim={dim})")

    origin = domain.get("origin")
    if isinstance(origin, list) and len(origin) != dim:
        fixed = (list(origin) + [0.0] * dim)[:dim]
        changes.append(("domain.origin", fixed))
        notes.append(f"origin 补齐/截断为 {dim} 维 → {fixed}")

    if (
        (raw.get("problem") or {}).get("type") != "transient_heat"
        and (_is_moving_gaussian(raw) or _has_time_dependent_surface_source(raw))
        and _transient_ready(raw)
    ):
        changes.append(("problem.type", "transient_heat"))
        notes.append("移动/定时热源随时间变化 → problem.type=transient_heat")

    if not changes:
        return None
    return RepairProposal(
        tier="D", changes=changes, rationale="确定性修正 schema 违规: " + "; ".join(notes)
    )


def autofix_schema(raw: dict) -> tuple[dict, RepairProposal] | None:
    """Apply `propose_schema_patch`, keeping the result only if it now validates.

    A fix that does not actually fix is not a fix: if the patched dict still fails
    the schema there is more wrong than tier D can see, and the caller should fall
    back to reporting the error. Returns (patched_dict, proposal) on success.
    """
    proposal = propose_schema_patch(raw)
    if proposal is None:
        return None

    patched = copy.deepcopy(raw)
    for path, value in proposal.changes:
        keys = path.split(".")
        cursor = patched
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = value

    try:
        HeatDSL.from_dict(patched)
    except ValidationError:
        return None
    return patched, proposal


# Actionable guidance keyed on the schema's own error text (we author those
# strings in `dsl/schema.py`, so matching on them is stable). pydantic's raw
# message says *what* is wrong; this says what to do about it.
_SCHEMA_GUIDANCE: tuple[tuple[str, str], ...] = (
    ("must have length", "数组长度必须等于 domain.dim;确认是维度写错还是数组写错"),
    ("requires shape", "shape/element 必须与 dim 匹配: 2D→rectangle+quad|tri, 3D→box+hex|tet"),
    ("must all be > 0", "物理量必须为正;若数值离谱请检查单位换算"),
    ("must all be >= 1", "网格每轴分辨率至少为 1"),
    (
        "pure-Neumann steady heat is singular",
        "稳态至少需要一个 dirichlet 或 convection 面;若确实全绝热,应改为 transient_heat 并给初温",
    ),
    ("needs numerics.time", "瞬态必须给 numerics.time 的 t_end 与 dt"),
    ("needs physics.initial_temperature", "瞬态必须给 physics.initial_temperature"),
    ("needs transient_heat", "随时间变化的热源要求 problem.type='transient_heat'"),
    ("needs problem.type", "随时间变化的热源要求 problem.type='transient_heat'"),
    ("mutually exclusive", "高斯源位置三选一: center | center+velocity | path,不可并存"),
    ("at least 2 waypoints", "path 至少需要 2 个路点"),
    ("strictly increasing", "path 各路点的 t 必须严格递增"),
    ("requires domain.mesh.backend", "physics.regions 只能配 gmsh 后端;单材料请用 physics.material"),
    ("builtin backend needs", "builtin 后端必须给 physics.material.conductivity"),
    ("needs at least one region", "gmsh generate 模式至少需要一个 region"),
    ("needs mesh.geo_file", "geometry='file' 必须给 mesh.geo_file"),
    ("overlap", "region 的 box 互相重叠;调整边界使其互不相交"),
    ("gap", "region 的 box 未覆盖整个域;补齐缺口或留一个不带 box 的背景块"),
)


def schema_error_guidance(message: str) -> str:
    """Actionable hint for a schema error message, or "" when none applies."""
    for needle, hint in _SCHEMA_GUIDANCE:
        if needle in message:
            return hint
    return ""
