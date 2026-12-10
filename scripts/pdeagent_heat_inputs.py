"""Public inputs for the PDEAgent-Bench v2 heat subset."""

from __future__ import annotations

import json
import re
from math import isclose, isfinite
from pathlib import Path

from agent_mfem.dsl.faces import FACES_BY_DIM

_DIMENSIONS = {"unit_square": 2, "unit_cube": 3}
_AXIS_COUNTS = ("nx", "ny", "nz")


def _case_id(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is None:
        raise ValueError(f"Unsafe PDEAgent-Bench case ID {value!r}")
    return value


def _equation_type(case: dict) -> str | None:
    return case.get("oracle_config", {}).get("pde", {}).get("type")


def _dimension(case: dict) -> int:
    domain = case.get("oracle_config", {}).get("domain", {}).get("type")
    if domain not in _DIMENSIONS:
        raise ValueError(f"Heat case {case.get('id')!r} has unsupported domain {domain!r}")
    return _DIMENSIONS[domain]


def select_heat_cases(
    dataset: Path, *, dimension: int | None = None, case_ids: list[str] | None = None,
) -> list[dict]:
    """Read the JSONL subset, keeping explicit case IDs in caller order."""
    if dimension is not None and dimension not in (2, 3):
        raise ValueError("Heat case dimension must be 2 or 3")
    requested = None if case_ids is None else [_case_id(value) for value in case_ids]
    if requested is not None and len(set(requested)) != len(requested):
        raise ValueError("Requested heat case IDs must be unique")

    cases = {}
    with dataset.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            case = json.loads(line)
            if not isinstance(case, dict):
                raise ValueError(f"Dataset line {number} must be a JSON object")
            name = _case_id(case.get("id"))
            if name in cases:
                raise ValueError(f"Duplicate case ID {name!r} in data set")
            cases[name] = case

    if requested is None:
        return [case for case in cases.values() if _equation_type(case) == "heat"
                and (dimension is None or _dimension(case) == dimension)]

    selected = []
    for name in requested:
        if name not in cases:
            raise ValueError(f"Unknown case ID {name!r}")
        case = cases[name]
        if _equation_type(case) != "heat":
            raise ValueError(f"Case {name!r} is not a heat case")
        dim = _dimension(case)
        if dimension is not None and dim != dimension:
            raise ValueError(f"Case {name!r} is {dim}D, expected {dimension}D")
        selected.append(case)
    return selected


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _scalar(value: object, name: str) -> float | str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return _number(value, name)


def public_heat_input(case: dict) -> dict:
    """Extract the public problem and grid, without oracle or reference metadata."""
    case_id = _case_id(case.get("id"))
    if _equation_type(case) != "heat":
        raise ValueError(f"Case {case_id!r} is not a heat case")
    dim = _dimension(case)
    config = case["oracle_config"]
    pde = config["pde"]
    time = pde["time"]
    if _number(time.get("t0", 0), "t0") != 0:
        raise ValueError(f"Case {case_id!r} needs t0 = 0")
    if time.get("scheme", "backward_euler") != "backward_euler":
        raise ValueError(f"Case {case_id!r} needs backward Euler")
    t_end = _number(time["t_end"], "t_end")
    dt_hint = _number(time["dt"], "dt")
    if t_end <= 0 or dt_hint <= 0:
        raise ValueError(f"Case {case_id!r} needs positive t_end and dt")

    conductivity = pde.get("coefficients", {}).get("kappa", {"type": "constant", "value": 1})
    kind = conductivity.get("type")
    if kind == "constant":
        k = _number(conductivity["value"], "kappa")
    elif kind == "expr":
        k = _scalar(conductivity["expr"], "kappa expression")
    else:
        raise ValueError(f"Case {case_id!r} has unsupported conductivity type {kind!r}")

    boundary = config["bc"].get("dirichlet", {})
    if boundary.get("on") != "all" or set(config["bc"]) != {"dirichlet"}:
        raise ValueError(f"Case {case_id!r} needs a common Dirichlet formula on all faces")
    output = config["output"]
    if output.get("format") != "npz":
        raise ValueError(f"Case {case_id!r} needs an NPZ evaluation grid")
    grid_spec = output["grid"]
    bbox = [_number(value, "grid bbox") for value in grid_spec["bbox"]]
    if len(bbox) != 2 * dim or any(not 0 <= low < high <= 1 for low, high in zip(bbox[::2], bbox[1::2])):
        raise ValueError(f"Case {case_id!r} has invalid unit-domain grid bounds")
    counts = {axis: grid_spec[axis] for axis in _AXIS_COUNTS[:dim]}
    if any(type(count) is not int or count < 2 for count in counts.values()):
        raise ValueError(f"Case {case_id!r} needs at least two grid samples per axis")

    source, initial = pde.get("source_term"), pde.get("initial_condition")
    return {
        "case_id": case_id,
        "dimension": dim,
        "origin": [0.0] * dim,
        "size": [1.0] * dim,
        "k": k,
        "source": _scalar(0 if source is None else source, "source_term"),
        "initial": _scalar(0 if initial is None else initial, "initial_condition"),
        "boundary": _scalar(boundary["value"], "Dirichlet value"),
        "t_end": t_end,
        "dt_hint": dt_hint,
        "grid": {"bbox": bbox, **counts},
    }


def heat_prompt(spec: dict) -> str:
    """Form a Chinese natural-language task from the public problem only."""
    case_id = _case_id(spec["case_id"])
    geometry, mesh = ("二维单位正方形", "32×32 的四边形") if spec["dimension"] == 2 else (
        "三维单位立方体", "12×12×12 的六面体"
    )
    return (
        f"请计算{geometry}上的瞬态热传导，区域最小角点位于坐标原点，各方向边长 1 m。\n"
        f"采用归一化材料，密度 1 kg/m³，比热容 1 J/(kg·K)，导热系数 k = {spec['k']} W/(m·K)。\n"
        f"体热源 Q = {spec['source']} W/m³，t = 0 时初始温度 T0 = {spec['initial']} °C。\n"
        f"所有外表面均施加定温边界 T = {spec['boundary']} °C。公式使用米为单位的全局坐标和秒为单位的 t。\n"
        f"用后向欧拉从 0 s 求解到 {spec['t_end']} s。时间步长 {spec['dt_hint']} s 作为初始值，允许调整，"
        "所选步长须能用整数步达到指定终止时刻。\n"
        f"以 {mesh}网格作为初始设置，允许调整网格。有限元阶数 2 作为初始值，允许调整。\n"
        f"输出最终温度场，产物名称使用 {case_id}。"
    )


def _formula_or_constant(value: float | str) -> float | dict:
    if isinstance(value, str):
        return {"type": "expression", "expression": value}
    return value


def heat_dsl(spec: dict) -> dict:
    """Build the fixed numerical baseline from exactly the same public data."""
    dim = spec["dimension"]
    dt, t_end = spec["dt_hint"], spec["t_end"]
    step_ratio = t_end / dt
    if not isfinite(step_ratio) or not isclose(step_ratio, round(step_ratio), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Case {spec['case_id']!r} needs t_end to be an integer number of time steps")
    steps = round(step_ratio)
    if steps < 1:
        raise ValueError(f"Case {spec['case_id']!r} needs at least one time step")

    source = _formula_or_constant(spec["source"])
    boundary = {"type": "dirichlet", "temperature": _formula_or_constant(spec["boundary"])}
    return {
        "problem": {"type": "transient_heat"},
        "domain": {
            "dim": dim, "shape": "rectangle" if dim == 2 else "box",
            "origin": spec["origin"], "size": spec["size"],
            "mesh": {"element": "quad" if dim == 2 else "hex", "resolution": [32 if dim == 2 else 12] * dim},
        },
        "physics": {
            "material": {"conductivity": _formula_or_constant(spec["k"]), "density": 1, "specific_heat": 1},
            "source": source if isinstance(source, dict) else {"type": "constant", "value": source},
            "initial_temperature": _formula_or_constant(spec["initial"]),
            "boundary": {face: boundary for face in FACES_BY_DIM[dim]},
        },
        "numerics": {"fem": {"order": 2}, "time": {"dt": dt, "t_end": t_end, "scheme": "backward_euler"}},
        "output": {"name": _case_id(spec["case_id"]), "save_every": steps},
    }
