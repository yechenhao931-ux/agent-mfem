"""Validated scalar expressions in global coordinates and optional time."""

from __future__ import annotations

import ast
from collections.abc import Sequence
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_mfem.dsl.faces import FACE_TANGENT_AXES
from agent_mfem.dsl.time_function import Interval, _bounds, _cpp, _parse

_AXES = ("x", "y", "z")
_VARIABLES = (*_AXES, "t")
_CPP_VARIABLES = {axis: f"position({i})" for i, axis in enumerate(_AXES)} | {"t": "t"}
_MAX_NODES = 320
_UPPER_FACES = {"right", "back", "top"}


class FieldExpression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["expression"] = "expression"
    expression: str = Field(
        ..., min_length=1, max_length=1024,
        description="Scalar formula in the field's units. Global coordinates x, y, z are in "
        "metres (z only in 3D). t is in seconds, where time dependence is supported. Use numbers, pi, "
        "+ - * /, ** with an integer literal in [-16,16], and sin/cos/exp/sqrt/log/abs.",
    )

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, value: str) -> str:
        value = value.strip()
        _parse(value, _VARIABLES, _MAX_NODES, field=True)
        return value

    @property
    def uses_time(self) -> bool:
        return self._uses_variable("t")

    def _uses_variable(self, name: str) -> bool:
        tree = _parse(self.expression, _VARIABLES, _MAX_NODES, field=True)
        return any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(tree))

    def validate_dimension(self, dim: int) -> None:
        """Check whether the formula can be evaluated in a domain of this dimension."""
        if dim not in (2, 3):
            raise ValueError("Field expression requires a 2D or 3D domain")
        if dim == 2 and self._uses_variable("z"):
            raise ValueError("Field expression variable z requires a 3D domain")

    def bounds(
        self,
        origin: Sequence[float],
        size: Sequence[float],
        *,
        t_start: float = 0.0,
        t_end: float = 0.0,
        face: str | None = None,
    ) -> Interval:
        """Return a conservative range over a box or a named face and the time interval."""
        if len(origin) != len(size):
            raise ValueError("Field expression needs origin and size of matching dimension (2 or 3)")
        self.validate_dimension(len(size))
        if not all(math.isfinite(t) for t in (t_start, t_end)) or t_start < 0 or t_end < t_start:
            raise ValueError("Field expression needs a finite nonnegative ordered time interval")

        intervals = {"t": (t_start, t_end)}
        for axis, lower, extent in zip(_AXES, origin, size):
            upper = lower + extent
            if extent <= 0 or not all(math.isfinite(v) for v in (lower, extent, upper)):
                raise ValueError("Field expression needs a finite origin and positive finite domain size")
            intervals[axis] = (lower, upper)
        if face is not None:
            tangent = FACE_TANGENT_AXES[len(size)].get(face)
            if tangent is None:
                raise ValueError(f"Field expression face {face!r} is not valid in {len(size)}D")
            normal = next(i for i in range(len(size)) if i not in tangent)
            axis = _AXES[normal]
            coordinate = intervals[axis][int(face in _UPPER_FACES)]
            intervals[axis] = (coordinate, coordinate)
        return _bounds(_parse(self.expression, _VARIABLES, _MAX_NODES, field=True), intervals)

    def to_cpp(self) -> str:
        """Lower the validated expression to a C++ scalar using position and optional t."""
        return _cpp(_parse(self.expression, _VARIABLES, _MAX_NODES, field=True), _CPP_VARIABLES)
