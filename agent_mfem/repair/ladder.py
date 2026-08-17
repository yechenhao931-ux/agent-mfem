"""Tier-H repairs: a fixed escalation ladder for L2 runtime failures.

Unlike L1, a solver failure has no single correct answer — but it does have a
well-established *order of things to try*. Encoding that order as a ladder buys
three things over letting the LLM pick freely: it is reproducible, it costs
nothing, and it cannot stall (each rung is consumed at most once).

    not_converged: raise the iteration budget → add Jacobi → switch to GMRES
                   → loosen the tolerance
    timeout:       add Jacobi (fewer iterations, same accuracy) → coarsen the mesh

Rungs are *guarded*: a rung whose precondition no longer holds (the budget is
already at the cap, Jacobi is already on) is skipped rather than wasted, so the
ladder always advances to something that actually changes the DSL.

**The consumed-rung map must be persisted across flow re-entry** (the caller keeps
it in `state["ladder"]`). Without that, every re-entry would re-propose rung 0 and
the loop would burn its whole budget bumping the same field.
"""

from __future__ import annotations

from typing import Any, Callable

from agent_mfem.repair.policy import RepairProposal

_MAX_ITER_CAP = 20_000  # beyond this, a bigger budget is not the problem
_SANE_MAX_ITER = 1_000  # the schema default: a starved budget is restored to here
_TOL_CAP = 1e-6  # loosest tolerance we are willing to accept
_MIN_RESOLUTION = 4  # never coarsen a mesh below this many cells per axis

# A rung maps the current DSL to a single (path, value) change, or None when its
# precondition does not hold and it should be skipped.
Rung = Callable[[Any], "tuple[str, Any] | None"]


def _raise_iteration_budget(dsl: Any) -> tuple[str, Any] | None:
    """Restore a starved budget to the schema default, or multiply an ample one.

    A deliberately starved `max_iter` (the classic 2 or 3) must jump straight back
    to a workable budget — scaling it by 5 would only reach 10 and fail again on
    the one rung this ladder allots to the iteration count.
    """
    current = dsl.numerics.solver.max_iter
    if current >= _MAX_ITER_CAP:
        return None
    return ("numerics.solver.max_iter", min(max(current * 5, _SANE_MAX_ITER), _MAX_ITER_CAP))


def _enable_jacobi(dsl: Any) -> tuple[str, Any] | None:
    if dsl.numerics.solver.preconditioner != "none":
        return None
    return ("numerics.solver.preconditioner", "jacobi")


def _switch_to_gmres(dsl: Any) -> tuple[str, Any] | None:
    if dsl.numerics.solver.type != "cg":
        return None
    return ("numerics.solver.type", "gmres")


def _loosen_tolerance(dsl: Any) -> tuple[str, Any] | None:
    current = dsl.numerics.solver.tol
    if current >= _TOL_CAP:
        return None
    return ("numerics.solver.tol", min(current * 100, _TOL_CAP))


def _coarsen_mesh(dsl: Any) -> tuple[str, Any] | None:
    resolution = list(dsl.domain.mesh.resolution)
    coarser = [max(_MIN_RESOLUTION, r // 2) for r in resolution]
    if coarser == resolution:
        return None
    return ("domain.mesh.resolution", coarser)


_LADDERS: dict[str, list[tuple[str, Rung]]] = {
    "not_converged": [
        ("raise_iteration_budget", _raise_iteration_budget),
        ("enable_jacobi", _enable_jacobi),
        ("switch_to_gmres", _switch_to_gmres),
        ("loosen_tolerance", _loosen_tolerance),
    ],
    "timeout": [
        ("enable_jacobi", _enable_jacobi),
        ("coarsen_mesh", _coarsen_mesh),
    ],
}

# Failure classes with no ladder (nan / out_of_bounds / crash) need a physical
# judgement call — those fall through to the LLM tier by design.
LADDER_CLASSES = frozenset(_LADDERS)


def propose_ladder_patch(
    klass: str, dsl: Any, consumed: dict[str, int]
) -> RepairProposal | None:
    """Next unconsumed, applicable rung for `klass`.

    **Mutates `consumed`** to record how far up the ladder we have climbed — that
    is what makes re-entry advance instead of repeating. Returns None when the
    class has no ladder or the ladder is exhausted, i.e. fall through to tier L.
    """
    rungs = _LADDERS.get(klass)
    if not rungs:
        return None

    for index in range(consumed.get(klass, 0), len(rungs)):
        name, rung = rungs[index]
        change = rung(dsl)
        if change is None:
            continue  # precondition no longer holds — skip, do not waste the step
        consumed[klass] = index + 1
        path, value = change
        return RepairProposal(
            tier="H",
            changes=[change],
            rationale=f"{klass}: 按固定升级阶梯第 {index + 1} 级 — {name} ({path}={value})",
            ladder_step=name,
        )

    consumed[klass] = len(rungs)
    return None
