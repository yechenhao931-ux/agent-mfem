"""Piecewise scalar data with explicit time intervals in seconds."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from agent_mfem.dsl.faces import FACES_BY_DIM
from agent_mfem.dsl.field_expression import FieldExpression
from agent_mfem.dsl.time_function import Interval

_Value = FiniteFloat | FieldExpression


class PiecewiseBranch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    t_start: FiniteFloat = Field(ge=0, description="Inclusive start time in seconds.")
    t_end: FiniteFloat = Field(gt=0, description="Exclusive end time in seconds.")
    value: _Value = Field(description="Constant or field expression on this interval.")

    @model_validator(mode="after")
    def _check_duration(self) -> PiecewiseBranch:
        if self.t_end <= self.t_start:
            raise ValueError("Piecewise branch needs t_end > t_start")
        return self


class PiecewiseExpression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["piecewise"] = "piecewise"
    branches: list[PiecewiseBranch] = Field(
        min_length=1, max_length=32,
        description="Chronological nonoverlapping intervals [t_start, t_end).",
    )
    default: _Value = Field(description="Constant or field expression outside all branch intervals.")

    @model_validator(mode="after")
    def _check_order(self) -> PiecewiseExpression:
        for previous, current in zip(self.branches, self.branches[1:]):
            if current.t_start < previous.t_end:
                raise ValueError("Piecewise branches must be chronological and must not overlap")
        return self

    @property
    def uses_time(self) -> bool:
        return True

    def to_cpp(self) -> str:
        """Lower to nested C++ conditionals so only the active value is evaluated."""
        def cpp(value: _Value) -> str:
            return value.to_cpp() if isinstance(value, FieldExpression) else repr(value)

        result = cpp(self.default)
        for branch in reversed(self.branches):
            start, end = branch.t_start, branch.t_end
            result = f"((t >= {start!r} && t < {end!r}) ? {cpp(branch.value)} : {result})"
        return result

    def bounds(
        self, origin: Sequence[float], size: Sequence[float], *, t_end: float,
        face: str | None = None,
    ) -> Interval:
        """Bound each value on the closure of the times when it can be selected."""
        dim = len(size)
        if dim not in FACES_BY_DIM or len(origin) != dim:
            raise ValueError("Piecewise expression needs origin and size of matching dimension (2 or 3)")
        if face is not None and face not in FACES_BY_DIM[dim]:
            raise ValueError(f"Piecewise expression face {face!r} is not valid in {dim}D")
        if not isfinite(t_end) or t_end < 0:
            raise ValueError("Piecewise expression needs a finite nonnegative time horizon")

        # An inactive expression still has to compile for the same mesh dimension.
        for value in [self.default, *(branch.value for branch in self.branches)]:
            if isinstance(value, FieldExpression):
                value.validate_dimension(dim)

        ranges: list[Interval] = []

        def include(value: _Value, start: float, end: float) -> None:
            interval = (value.bounds(origin, size, t_start=start, t_end=end, face=face)
                        if isinstance(value, FieldExpression) else (value, value))
            ranges.append(interval)

        cursor = 0.0
        for branch in self.branches:
            if branch.t_start > t_end:
                break
            if cursor < branch.t_start:
                include(self.default, cursor, branch.t_start)
            include(branch.value, branch.t_start, min(branch.t_end, t_end))
            cursor = branch.t_end
            if cursor > t_end:
                break

        if cursor <= t_end:
            # No branch covers t_end. Include the default even for the lone
            # endpoint where the final interval ends exactly at the horizon.
            include(self.default, cursor, t_end)
        return min(lo for lo, _ in ranges), max(hi for _, hi in ranges)
