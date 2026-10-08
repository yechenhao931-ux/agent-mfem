"""External acceptance contracts and uniform results; never used in Agent prompts."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

CASE100_CONTRACT = Path(__file__).resolve().parent.parent / "benchmark/contracts/case100.json"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Requirement(_Model):
    field: str = Field(min_length=1)
    category: Literal["physics", "numerics", "output"] = "physics"
    op: Literal["equal", "one_of"] = "equal"
    expected: JsonValue

    @model_validator(mode="after")
    def check_choices(self):
        if self.op == "one_of" and (not isinstance(self.expected, list) or not self.expected):
            raise ValueError("one_of requires a nonempty list")
        return self


class NumericalContract(_Model):
    reference_gf: str = Field(min_length=1)
    time_s: float = Field(gt=0)
    probe_per_axis: int = Field(ge=3)
    max_relative_error: float = Field(gt=0, lt=1)
    threshold_status: Literal["engineering_demo_not_calibrated", "calibrated"]

    @model_validator(mode="after")
    def odd_probes(self):
        if self.probe_per_axis % 2 == 0:
            raise ValueError("probe_per_axis must be odd")
        return self


class AcceptanceContract(_Model):
    schema_version: Literal[1]
    case_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    problem_family: str
    description: str
    requirements: list[Requirement] = Field(min_length=1)
    numerical: NumericalContract
    output_times_s: list[float] = Field(min_length=1)
    limitations: list[str]

    @model_validator(mode="after")
    def unique_and_consistent(self):
        fields = [r.field for r in self.requirements]
        if len(fields) != len(set(fields)):
            raise ValueError("requirement fields must be unique")
        times = self.output_times_s
        if times[0] != 0 or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("output times must start at zero and increase")
        if times[-1] != self.numerical.time_s:
            raise ValueError("last output time must match numerical comparison time")
        return self


def load_contract(path: Path = CASE100_CONTRACT) -> AcceptanceContract:
    return AcceptanceContract.model_validate_json(path.read_text(encoding="utf-8"))


def equal(actual, expected) -> bool:
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(equal(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        return (isinstance(actual, (float, int)) and not isinstance(actual, bool)
                and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12))
    return type(actual) is type(expected) and actual == expected


def _json_safe(value):
    """Keep diagnostic NaN/Inf visible while emitting standards-compliant JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def check_result(name, category, status, *, expected=None, actual=None, message="") -> dict:
    return {"name": name, "category": category, "status": status, "required": True,
            "expected": _json_safe(expected), "actual": _json_safe(actual), "message": message}


def overall(checks: list[dict]) -> str:
    states = {c["status"] for c in checks if c["required"]}
    # Missing evidence is never silently considered a pass.
    for status in ("error", "fail", "not_run"):
        if status in states:
            return "incomplete" if status == "not_run" else status
    return "pass" if states == {"pass"} else "incomplete"


def check_requirements(raw: dict, contract: AcceptanceContract) -> tuple[object | None, list[dict]]:
    from agent_mfem.dsl import HeatDSL

    try:
        dsl = HeatDSL.from_dict(copy.deepcopy(raw))
    except (ValidationError, TypeError, ValueError) as exc:
        return None, [check_result("dsl.schema", "schema", "fail", message=str(exc))]
    data = dsl.normalized()
    # Derived facts ignore irrelevant names/order and expose the physical values.
    data["domain"]["void_boxes"] = sorted(v.min + v.max for v in dsl.domain.voids)
    step = dsl.numerics.time
    data["output"]["interval_seconds"] = (
        step.dt * dsl.output.save_every if step and dsl.output.save_every else None)
    checks = [check_result("dsl.schema", "schema", "pass")]
    for rule in contract.requirements:
        actual = data
        found = True
        try:
            for part in rule.field.split("."):
                if isinstance(actual, list):
                    actual = len(actual) if part == "count" else actual[int(part)]
                else:
                    actual = actual[part]
        except (KeyError, IndexError, TypeError, ValueError):
            actual, found = None, False
        matches = any(equal(actual, v) for v in rule.expected) if rule.op == "one_of" else equal(actual, rule.expected)
        checks.append(check_result(rule.field, rule.category, "pass" if found and matches else "fail",
                                   expected=rule.expected, actual=actual,
                                   message="" if found else "required field missing"))
    return dsl, checks
