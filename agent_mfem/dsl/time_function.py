"""Restricted scalar expressions and conservative interval bounds."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from functools import lru_cache
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_TIME_FUNCTIONS = ("sin", "cos", "exp")
_FIELD_FUNCTIONS = (*_TIME_FUNCTIONS, "sqrt", "log", "abs")
_OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_TIME_VARIABLES = ("t",)
_TIME_MAX_NODES = 80
_MAX_POWER = 16
Interval = tuple[float, float]


def _integer_power(node: ast.expr) -> int:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) is not int or abs(node.value) > _MAX_POWER:
        raise ValueError(f"Expression exponent must be an integer literal in [-{_MAX_POWER}, {_MAX_POWER}]")
    return sign * node.value


@lru_cache(maxsize=256)
def _parse(
    expression: str,
    variables: tuple[str, ...],
    max_nodes: int,
    *,
    field: bool = False,
) -> ast.expr:
    label = "Field expression" if field else "Time expression"
    functions = _FIELD_FUNCTIONS if field else _TIME_FUNCTIONS
    try:
        tree = ast.parse(expression, mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} has invalid syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        raise ValueError(f"{label} exceeds {max_nodes} AST nodes")

    def validate(node: ast.expr) -> None:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            try:
                valid = math.isfinite(float(node.value))
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("Expression numbers must be finite")
        elif isinstance(node, ast.Name) and (node.id in variables or node.id == "pi"):
            return
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            validate(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            validate(node.left)
            validate(node.right)
        elif field and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            validate(node.left)
            _integer_power(node.right)
        elif (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in functions and len(node.args) == 1 and not node.keywords
        ):
            validate(node.args[0])
        else:
            operators = "+ - * / **" if field else "+ - * /"
            raise ValueError(
                f"Only numbers, {', '.join(variables)}, pi, {operators}, "
                f"{'/'.join(functions)}(single argument) are supported"
            )

    validate(tree)
    return tree


def _bounds(node: ast.expr, variables: Mapping[str, Interval]) -> Interval:
    try:
        bounds = _calculate_bounds(node, variables)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Expression has nonfinite values in the simulated interval") from exc
    if not all(math.isfinite(value) for value in bounds):
        raise ValueError("Expression has nonfinite bounds in the simulated interval")
    return bounds


def _calculate_bounds(node: ast.expr, variables: Mapping[str, Interval]) -> Interval:
    if isinstance(node, ast.Constant):
        value = float(node.value)
        return value, value
    if isinstance(node, ast.Name):
        return (math.pi, math.pi) if node.id == "pi" else variables[node.id]
    if isinstance(node, ast.UnaryOp):
        lo, hi = _bounds(node.operand, variables)
        return (-hi, -lo) if isinstance(node.op, ast.USub) else (lo, hi)
    if isinstance(node, ast.BinOp):
        a, b = _bounds(node.left, variables)
        if isinstance(node.op, ast.Pow):
            power = _integer_power(node.right)
            crosses_zero = a <= 0 <= b
            if power < 0 and crosses_zero:
                raise ValueError("Negative expression power may have a zero base in the simulated interval")
            candidates = (a ** power, b ** power)
            if power > 0 and power % 2 == 0 and crosses_zero:
                return 0.0, max(candidates)
            return min(candidates), max(candidates)

        c, d = _bounds(node.right, variables)
        if isinstance(node.op, ast.Add):
            return a + c, b + d
        if isinstance(node.op, ast.Sub):
            return a - d, b - c
        if isinstance(node.op, ast.Mult):
            candidates = (a*c, a*d, b*c, b*d)
        else:
            if c <= 0 <= d:
                raise ValueError("Expression denominator may reach zero in the simulated interval")
            candidates = (a/c, a/d, b/c, b/d)
        return min(candidates), max(candidates)

    lo, hi = _bounds(node.args[0], variables)
    function = node.func.id
    if function == "exp":
        return math.exp(lo), math.exp(hi)
    if function == "sqrt":
        if lo < 0:
            raise ValueError("Expression sqrt argument must remain nonnegative in the simulated interval")
        return math.sqrt(lo), math.sqrt(hi)
    if function == "log":
        if lo <= 0:
            raise ValueError("Expression log argument must remain strictly positive in the simulated interval")
        return math.log(lo), math.log(hi)
    if function == "abs":
        if lo <= 0 <= hi:
            return 0.0, max(-lo, hi)
        return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))
    if hi - lo >= 2 * math.pi:
        return -1.0, 1.0
    sine = function == "sin"
    trig = math.sin if sine else math.cos
    values = [trig(lo), trig(hi)]
    shift = math.pi / 2 if sine else 0.0
    for n in range(math.ceil((lo-shift)/math.pi), math.floor((hi-shift)/math.pi) + 1):
        values.append(1.0 if n % 2 == 0 else -1.0)
    return min(values), max(values)


def _cpp(node: ast.expr, variables: Mapping[str, str]) -> str:
    if isinstance(node, ast.Constant):
        return repr(float(node.value))
    if isinstance(node, ast.Name):
        return repr(math.pi) if node.id == "pi" else variables[node.id]
    if isinstance(node, ast.UnaryOp):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return f"({sign}{_cpp(node.operand, variables)})"
    if isinstance(node, ast.BinOp):
        left = _cpp(node.left, variables)
        if isinstance(node.op, ast.Pow):
            return f"std::pow({left}, {_integer_power(node.right)})"
        return f"({left} {_OPERATORS[type(node.op)]} {_cpp(node.right, variables)})"
    function = "fabs" if node.func.id == "abs" else node.func.id
    return f"std::{function}({_cpp(node.args[0], variables)})"


class TimeExpression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["expression"] = "expression"
    expression: str = Field(
        ..., min_length=1, max_length=256,
        description="Scalar formula in the containing field units; t is seconds. "
        "Allowed: numbers, t, pi, + - * / and sin/cos/exp. Example: 100*sin(pi*t/40).",
    )

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, value: str) -> str:
        value = value.strip()
        _parse(value, _TIME_VARIABLES, _TIME_MAX_NODES)
        return value

    def bounds(self, start: float, end: float) -> Interval:
        if not all(math.isfinite(t) for t in (start, end)) or start < 0 or end < start:
            raise ValueError("Finite nonnegative ordered time interval required")
        return _bounds(_parse(self.expression, _TIME_VARIABLES, _TIME_MAX_NODES), {"t": (start, end)})

    def evaluate(self, t: float) -> float:
        return self.bounds(t, t)[0]

    def to_cpp(self) -> str:
        return _cpp(_parse(self.expression, _TIME_VARIABLES, _TIME_MAX_NODES), {"t": "t"})
