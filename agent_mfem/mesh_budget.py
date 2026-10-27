"""Structured-mesh estimates; actual MFEM DOFs remain authoritative."""
from math import comb, prod


def structured_dofs(dsl, resolution=None):
    mesh = dsl.domain.mesh
    if mesh.backend != "builtin":
        return None  # Gmsh resolution is a density hint, not an element count.
    counts = [n * 2**mesh.refine for n in (resolution or mesh.resolution)]
    p, dim = dsl.numerics.fem.order, dsl.domain.dim
    if p == 1 or mesh.element in ("quad", "hex"):
        return prod(p*n + 1 for n in counts)
    # Conservative upper bound: all local simplex DOFs, without sharing.
    return prod(counts) * (6 if dim == 3 else 2) * comb(p+dim, dim)


def bounded_resolution(dsl, requested, limit):
    """Only increase counts within a budget; never silently coarsen user data."""
    current = list(dsl.domain.mesh.resolution)
    target = [max(a,b) for a,b in zip(current, requested)]
    cost = structured_dofs(dsl, target)
    if cost is None or cost <= limit:
        return target
    if structured_dofs(dsl) >= limit:
        return current
    low, high = 0.0, 1.0
    best = current
    for _ in range(48):
        fraction = (low+high)/2
        trial = [a+int((b-a)*fraction) for a,b in zip(current,target)]
        if structured_dofs(dsl,trial) <= limit:
            low, best = fraction, trial
        else:
            high = fraction
    return best
