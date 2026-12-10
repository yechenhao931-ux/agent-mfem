"""Evaluator-only sampling and reference comparison for PDEAgent-Bench heat cases."""

from __future__ import annotations

import ast
from itertools import product
import json
import math
import operator
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from agent_mfem.probe import probe_field


PINNED_DATASET_SHA256 = "0a5dd8b8e8e490680f82afababf3d58547f7801018ff06c4ec089632626dba2e"
# The published source differs from that implied by the manufactured solution.
# https://github.com/YusanX/pde-agent-bench/issues/13
_INCONSISTENT_3D_HEAT = {
    "heat_3d_anisotropic_kappa",
    "heat_3d_basic_decay",
    "heat_3d_kappa_2",
    "heat_3d_kappa_contrast",
    "heat_3d_kappa_expr",
    "heat_3d_kappa_high",
    "heat_3d_long_time",
    "heat_3d_nonuniform_ic",
}
_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
_FUNCTIONS = {name: getattr(np, name) for name in ("sin", "cos", "exp", "log", "sqrt", "abs")}


def _grid_axes(case: dict) -> tuple[np.ndarray, ...]:
    grid = case["oracle_config"]["output"]["grid"]
    axes = "xyz" if "nz" in grid else "xy"
    bbox = grid["bbox"]
    if len(bbox) != 2 * len(axes):
        raise ValueError("Evaluation grid bbox does not match its dimension")
    coordinates = []
    for index, axis in enumerate(axes):
        lower, upper = map(float, bbox[2 * index:2 * index + 2])
        count = grid[f"n{axis}"]
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(f"Evaluation grid {axis} bounds must be finite and increasing")
        if type(count) is not int or count < 2:
            raise ValueError(f"Evaluation grid n{axis} must be an integer of at least 2")
        coordinates.append(np.linspace(lower, upper, count))
    return tuple(coordinates)


def sample_temperature(case: dict, mesh_file: Path, gf_file: Path, output_path: Path) -> np.ndarray:
    """Sample the MFEM field in official [y, x] or [z, y, x] grid order."""
    axes = _grid_axes(case)
    shape = tuple(len(axis) for axis in reversed(axes))
    points = [point[::-1] for point in product(*reversed(axes))]
    values = np.asarray(probe_field(mesh_file, gf_file, points), dtype=float)
    if values.shape != (len(points),) or not np.isfinite(values).all():
        raise ValueError("MFEM field must cover every evaluation point with a finite temperature")
    u = values.reshape(shape)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output:
        np.savez(output, u=u, **dict(zip("xyz", axes)))
    return u


def _evaluate_expression(node: ast.expr, values: dict) -> np.ndarray | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate_expression(node.left, values),
                                         _evaluate_expression(node.right, values))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_expression(node.operand, values)
        return -value if isinstance(node.op, ast.USub) else value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords):
        return _FUNCTIONS[node.func.id](_evaluate_expression(node.args[0], values))
    raise ValueError(f"Unsupported manufactured reference syntax: {ast.unparse(node)}")


def evaluate_temperature(
    case: dict, u: np.ndarray, *, dataset_sha256: str, oracle: dict | None = None,
) -> dict:
    """Compute evaluator-side grid metrics and optional calibrated accuracy gate."""
    axes = _grid_axes(case)
    shape = tuple(len(axis) for axis in reversed(axes))
    u = np.asarray(u, dtype=float)
    if u.shape != shape or not np.isfinite(u).all():
        raise ValueError(f"Expected a complete finite temperature grid of shape {shape}")
    excluded = dataset_sha256 == PINNED_DATASET_SHA256 and case["id"] in _INCONSISTENT_3D_HEAT
    score = dict.fromkeys(("reference_kind", "relative_l2", "absolute_l2", "rms_error", "max_error",
                           "score_error", "accuracy_target", "accuracy_pass", "reason"))
    score.update(status="reference_inconsistent" if excluded else "scored", excluded=excluded)
    if excluded:
        score["reason"] = "Published 3D heat source is inconsistent with the manufactured reference in this dataset"

    pde = case["oracle_config"]["pde"]
    exact = pde.get("manufactured_solution", {}).get("u")
    if oracle is not None:
        if tuple(oracle["reference_shape"]) != shape:
            raise ValueError(f"Expected an oracle reference grid of shape {shape}")
        reference = np.asarray(oracle["reference"], dtype=float).reshape(shape)
        score["reference_kind"] = "dolfinx_oracle"
    elif exact is not None:
        meshes = np.meshgrid(*reversed(axes), indexing="ij", sparse=True)
        values = {**dict(zip("xyz", reversed(meshes))), "pi": math.pi, "t": pde["time"]["t_end"]}
        tree = ast.parse(str(exact), mode="eval").body
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            reference = np.broadcast_to(_evaluate_expression(tree, values), shape)
        score["reference_kind"] = "manufactured_exact"
    else:
        if not excluded:
            score.update(status="reference_unavailable", reason="No manufactured or DOLFINx reference is available")
        return score

    if not np.isfinite(reference).all():
        raise ValueError("Heat reference must cover every evaluation point with a finite temperature")
    delta = (u - reference).ravel()
    absolute_l2 = float(np.linalg.norm(delta))
    reference_norm = float(np.linalg.norm(reference.ravel()))
    relative_l2 = absolute_l2 / reference_norm if reference_norm >= 1e-15 else None
    score_error = absolute_l2 if relative_l2 is None else relative_l2
    score.update(absolute_l2=absolute_l2, relative_l2=relative_l2, score_error=score_error,
                 rms_error=absolute_l2 / math.sqrt(delta.size), max_error=float(np.max(np.abs(delta))))
    if not all(math.isfinite(score[key]) for key in ("absolute_l2", "score_error", "rms_error", "max_error")):
        raise ValueError("Nonfinite heat benchmark error metrics")

    if oracle is not None and not excluded:
        eval_config = case["evaluation_config"]
        multiplier = float(eval_config.get("accuracy_tolerance", eval_config.get("tolerance", 1.2)))
        baseline = float(oracle["error"])
        if not math.isfinite(baseline) or baseline < 0 or not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("Invalid official baseline error or accuracy multiplier")
        target = max(multiplier * baseline, 1e-6)
        if not math.isfinite(target):
            raise ValueError("Nonfinite official accuracy target")
        score.update(accuracy_target=target, accuracy_pass=score_error <= target)
    return score


_ORACLE_CHILD = """
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from pdebench.oracle import OracleSolver

result = OracleSolver().solve(json.load(sys.stdin), solver_library="dolfinx")
payload = {
    "reference": [float(v) for v in result.reference.ravel()],
    "reference_shape": list(result.reference.shape),
    "error": float(result.baseline_error),
    "time": float(result.baseline_time),
}
Path(sys.argv[2]).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
"""


def run_dolfinx_oracle(case: dict, *, python: str, checkout: Path, workdir: Path) -> dict:
    """Call the upstream OracleSolver from a separate local Python environment."""
    executable = shutil.which(python)
    if executable is None:
        raise RuntimeError(f"DOLFINx oracle Python executable was not found: {python}")
    checkout = checkout.resolve()
    if not (checkout / "pdebench" / "oracle").is_dir():
        raise RuntimeError(f"PDEAgent-Bench oracle package was not found in {checkout}")
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    timeout = float(case["evaluation_config"]["timeout_sec"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("DOLFINx oracle timeout must be finite and positive")
    with tempfile.TemporaryDirectory(prefix=".dolfinx_oracle_", dir=workdir) as temp:
        result_path = Path(temp) / "oracle.json"
        try:
            process = subprocess.run(
                [str(Path(executable).absolute()), "-c", _ORACLE_CHILD, str(checkout), str(result_path)],
                input=json.dumps(case["oracle_config"], allow_nan=False), cwd=workdir,
                capture_output=True, timeout=timeout, text=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"DOLFINx oracle for {case['id']} timed out after {timeout:g} s") from exc
        if process.returncode or not result_path.is_file():
            detail = process.stderr.strip() or process.stdout.strip() or "missing oracle result"
            raise RuntimeError(f"DOLFINx oracle for {case['id']} failed: {detail[-2000:]}")
        return json.loads(result_path.read_text(encoding="utf-8"))
