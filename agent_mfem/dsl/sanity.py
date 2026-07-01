"""Domain-level sanity checks for validated heat DSL documents.

These checks are intentionally separate from ``schema.py``.  The schema enforces
hard validity (types, dimensions, well-posedness); sanity checks estimate whether
a valid setup is numerically meaningful enough to trust.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Any, Literal

from agent_mfem.dsl.schema import GaussianSource, HeatDSL


Severity = Literal["error", "warning", "suggestion"]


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
    return SanityReport(issues=check_gaussian_source_resolution(dsl))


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


def _cell_sizes(dsl: HeatDSL) -> list[float]:
    dom = dsl.domain
    return [dom.size[i] / dom.mesh.resolution[i] for i in range(dom.dim)]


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


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m agent_mfem.dsl.sanity input.json", file=sys.stderr)
        return 2
    dsl = HeatDSL.from_dict(json.loads(Path(argv[0]).read_text()))
    print(json.dumps(sanity_check(dsl).as_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
