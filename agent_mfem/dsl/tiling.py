"""Axis-aligned tiling of a rectangle/box by named material blocks.

The gmsh-backend "generate" path describes a heterogeneous domain as a list of
axis-aligned boxes (`physics.regions[*].box`). To mesh it conformingly we cut the
domain along every box edge, producing a structured grid of cells, and assign
each cell to the single region that contains it. This module is the shared
decomposition used by both the schema validator (to reject gaps/overlaps early)
and the .geo generator (to emit one surface/volume per cell).

A valid tiling: every grid cell is covered by exactly one region. Inclusion
boxes may not overlap each other. Cells covered by no inclusion box fall to the
single optional *background* region — a region whose box is omitted (`None`),
the "matrix" that fills the rest (e.g. two heat-source blocks embedded in a
block). With no background, an uncovered cell is a gap error (strict partition).
"""

from __future__ import annotations

from dataclasses import dataclass

_EPS = 1e-9


@dataclass(frozen=True)
class Cell:
    """One grid cell of the decomposition."""

    lo: tuple[float, ...]  # lower corner, per axis
    hi: tuple[float, ...]  # upper corner, per axis
    region: int  # 0-based index into the regions list


def _box_bounds(box: list[float], dim: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Split a flat box [x0,y0,(z0,)x1,y1,(z1)] into (lower, upper) corners."""
    if len(box) != 2 * dim:
        raise ValueError(f"region box must have {2 * dim} entries for dim={dim}, got {len(box)}")
    lo = tuple(box[:dim])
    hi = tuple(box[dim:])
    if any(hi[a] <= lo[a] for a in range(dim)):
        raise ValueError(f"region box has non-positive extent: lo={lo} hi={hi}")
    return lo, hi


def _cuts(lo: float, hi: float, edges: set[float]) -> list[float]:
    """Sorted cut coordinates within [lo, hi], snapping near-duplicates."""
    vals = sorted({lo, hi, *(e for e in edges if lo - _EPS <= e <= hi + _EPS)})
    out: list[float] = []
    for v in vals:
        if not out or v - out[-1] > _EPS:
            out.append(v)
    return out


def grid_cells(
    dim: int, origin: list[float], size: list[float], boxes: list[list[float] | None]
) -> list[Cell]:
    """Decompose the domain into grid cells, each tagged with its region index.

    `boxes` is aligned with the regions list; an entry of `None` marks the single
    optional background region (fills cells no inclusion box covers). Raises
    ValueError on >1 background, a box outside the domain, two inclusions
    overlapping, or — when there is no background — a cell covered by no box.
    """
    dlo = [origin[a] for a in range(dim)]
    dhi = [origin[a] + size[a] for a in range(dim)]

    bg_idx = [i for i, b in enumerate(boxes) if b is None]
    if len(bg_idx) > 1:
        raise ValueError(f"at most one background region (box omitted) allowed, got {len(bg_idx)}")
    background = bg_idx[0] if bg_idx else None

    # Inclusion boxes keep their original region index.
    incl = [(i, *_box_bounds(b, dim)) for i, b in enumerate(boxes) if b is not None]
    for i, lo, hi in incl:
        for a in range(dim):
            if lo[a] < dlo[a] - _EPS or hi[a] > dhi[a] + _EPS:
                raise ValueError(
                    f"region[{i}] box exceeds domain on axis {a}: "
                    f"[{lo[a]}, {hi[a]}] not within [{dlo[a]}, {dhi[a]}]"
                )

    # Cut coordinates per axis: domain edges plus every inclusion box edge.
    axis_cuts = []
    for a in range(dim):
        edges = {lo[a] for _, lo, _ in incl} | {hi[a] for _, _, hi in incl}
        axis_cuts.append(_cuts(dlo[a], dhi[a], edges))

    def _contains(lo: tuple, hi: tuple, c: tuple) -> bool:
        return all(lo[a] - _EPS <= c[a] <= hi[a] + _EPS for a in range(dim))

    # Iterate the cartesian product of per-axis intervals.
    intervals = [list(zip(cuts[:-1], cuts[1:])) for cuts in axis_cuts]
    cells: list[Cell] = []

    def _walk(axis: int, lo: list[float], hi: list[float]) -> None:
        if axis == dim:
            centroid = tuple((lo[a] + hi[a]) / 2 for a in range(dim))
            owners = [i for i, blo, bhi in incl if _contains(blo, bhi, centroid)]
            if len(owners) > 1:
                raise ValueError(
                    f"overlap in tiling: cell centered at {centroid} is in regions {owners}"
                )
            if owners:
                region = owners[0]
            elif background is not None:
                region = background
            else:
                raise ValueError(
                    f"gap in tiling: cell centered at {centroid} is in no region (and no background)"
                )
            cells.append(Cell(tuple(lo), tuple(hi), region))
            return
        for a0, a1 in intervals[axis]:
            _walk(axis + 1, lo + [a0], hi + [a1])

    _walk(0, [], [])
    return cells
