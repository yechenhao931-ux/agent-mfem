"""Validated expressions in global coordinates for initial data and body sources."""

from __future__ import annotations

import ast
from collections.abc import Sequence
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_mfem.dsl.time_function import Interval, _bounds, _cpp, _parse

_AXES = ("x", "y", "z")
_VARIABLES = (*_AXES, "t")
_CPP_VARIABLES = {axis: f"position({i})" for i, axis in enumerate(_AXES)} | {"t": "t"}
_MAX_NODES = 320


class FieldExpression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["expression"] = "expression"
    expression: str = Field(
        ..., min_length=1, max_length=1024,
        description="Scalar formula in the field's units. Global coordinates x, y, z are in "
        "metres (z only in 3D). t is in seconds, for transient sources only. Use numbers, pi, "
        "+ - * /, ** with an integer literal in [-16,16], and sin/cos/exp.",
    )

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, value: str) -> str:
        value = value.strip()
        _parse(value, _VARIABLES, _MAX_NODES, allow_power=True)
        return value

    @property
    def uses_time(self) -> bool:
        return self._uses_variable("t")

    def _uses_variable(self, name: str) -> bool:
        tree = _parse(self.expression, _VARIABLES, _MAX_NODES, allow_power=True)
        return any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(tree))

    def bounds(self, origin: Sequence[float], size: Sequence[float], *, t_end: float = 0.0) -> Interval:
        """Return a conservative range over the enclosing box and time interval."""
        if len(size) not in (2, 3) or len(origin) != len(size):
            raise ValueError("Field expression needs origin and size of matching dimension (2 or 3)")
        if len(size) == 2 and self._uses_variable("z"):
            raise ValueError("Field expression variable z requires a 3D domain")
        if not math.isfinite(t_end) or t_end < 0:
            raise ValueError("Field expression needs a finite nonnegative time horizon")

        intervals = {"t": (0.0, t_end)}
        for axis, lower, extent in zip(_AXES, origin, size):
            upper = lower + extent
            if extent <= 0 or not all(math.isfinite(v) for v in (lower, extent, upper)):
                raise ValueError("Field expression needs a finite origin and positive finite domain size")
            intervals[axis] = (lower, upper)
        return _bounds(_parse(self.expression, _VARIABLES, _MAX_NODES, allow_power=True), intervals)

    def to_cpp(self) -> str:
        """Lower the validated expression to a C++ scalar using position and optional t."""
        return _cpp(_parse(self.expression, _VARIABLES, _MAX_NODES, allow_power=True), _CPP_VARIABLES)
