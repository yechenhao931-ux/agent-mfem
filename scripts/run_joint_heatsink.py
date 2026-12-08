"""Parse one heatsink requirement, freeze the model and benchmark paired MFEM backends."""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_mfem.agent import parse_intent
from agent_mfem.dsl import HeatDSL, render
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.runner import compile_cpp, parse_diag, run_binary
from scripts.compare_fields import score

CASE = ROOT / "benchmark/joint_heatsink"
ARMS = ("cpu", "metal_uma")
LIMITS = {"relative_residual": 1e-3, "rms_K": 0.01, "max_K": 0.05,
          "top_mean_error_K": 0.1, "bottom_max_error_K": 0.001}


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_info():
    mfem = Path(os.getenv("MFEM_METAL_UMA_DIR", ROOT.parent / "mfem-4.8-metal-uma-opt"))
    fused = Path(os.getenv("MFEM_UMA_RECOMPUTE_DIR", ROOT.parent / "mfem-uma-recompute-metal"))
    inputs = [mfem / "build-metal-uma/libmfem.a", mfem / "build-metal-uma/config/_config.hpp",
              fused / "build/uma_fused_operator.o", fused / "build/uma_fused_operator34.o",
              fused / "shaders/uma_fused_diffusion34.metal"]
    return {"chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
            "build_sha256": {p.name: sha(p) for p in inputs}}


def same_value(actual, wanted):
    if isinstance(wanted, (float, int)):
        return isinstance(actual, (int, float)) and math.isclose(actual, wanted, rel_tol=1e-10, abs_tol=1e-12)
    if isinstance(wanted, list):
        return isinstance(actual, list) and len(actual) == len(wanted) and all(
            same_value(a, w) for a, w in zip(actual, wanted))
    if isinstance(wanted, dict):
        return isinstance(actual, dict) and actual.keys() == wanted.keys() and all(
            same_value(actual[k], v) for k, v in wanted.items())
    return actual == wanted


def grade(raw, contract):
    differences = {}
    for path, expected in contract.items():
        actual = raw
        for key in path.split("."):
            actual = actual.get(key) if isinstance(actual, dict) else None
        if path == "physics.source.velocity" and actual is None:
            actual = [0, 0, 0]
        if not same_value(actual, expected):
            differences[path] = {"expected": expected, "actual": actual}
    return differences


async def freeze(out, prompt, replay, info):
    if replay:
        info.update(mode="replay", parse_s=None)
        return HeatDSL.model_validate_json(replay.read_text()).normalized()
    info["mode"] = "live_nl"
    def reject_question(items):
        raise ValueError(f"需求解析要求补充信息：{items}")

    with RunLogger(out / "llm") as log:
        llm = LLMClient(logger=log, temperature=0.1)
        info.update(model=llm.model, temperature=llm.temperature)
        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(parse_intent(llm, prompt, ask_user=reject_question), 180)
            info.update(rounds=result.rounds, assumptions=result.assumptions)
            return result.dsl.normalized()
        finally:
            info.update(parse_s=time.perf_counter() - start, usage=log.usage_summary())


def exact_top_mean():
    # With insulated sides: k * mean(T_top - T_bottom) = q_in * Lz + integral(z * mean_xy(Q) dz).
    sigma, height, cz = 0.015, 0.05, 0.035
    def gaussian_integral(length, center):
        scale = math.sqrt(2) * sigma
        return sigma * math.sqrt(math.pi / 2) * (
            math.erf((length - center) / scale) + math.erf(center / scale))

    xy_mean = (gaussian_integral(0.1, 0.05) / 0.1) ** 2
    z_moment = cz * gaussian_integral(height, cz) + sigma**2 * (
        math.exp(-0.5 * (cz / sigma)**2) - math.exp(-0.5 * ((height - cz) / sigma)**2))
    return (1e4 * height + 5e7 * xy_mean * z_moment) / 150


def boundary_check(mesh, gf):
    xy = sample_grid([0.1, 0.1], 17)
    values = probe_field(mesh, gf, [(x, y, z) for z in (0, 0.05) for x, y in xy])
    if any(v is None or not math.isfinite(v) for v in values):
        raise ValueError("底面或顶面温度探针缺失")
    top_mean = statistics.mean(values[len(xy):])
    return {"top_mean_K": top_mean, "top_mean_error_K": abs(top_mean - exact_top_mean()),
            "bottom_max_error_K": max(abs(v) for v in values[:len(xy)])}


def run_arm(folder, raw, side, backend, record):
    folder.mkdir()
    trial = deepcopy(raw)
    trial["domain"]["mesh"]["resolution"] = [side, side, side // 2]
    trial["numerics"]["solver"]["backend"] = backend
    trial["output"]["name"] = "field"
    save(folder / "input.json", trial)
    started = time.perf_counter()
    rendered = render(HeatDSL.from_dict(trial), dump_solution=True)
    if rendered.backend != backend:
        raise ValueError(f"请求 {backend}，实际生成 {rendered.backend}")
    cpp = folder / "simulation.cpp"
    cpp.write_text(rendered.code)
    compiled = time.perf_counter()
    record.update(render_s=compiled - started, cpp_sha256=sha(cpp))
    ok, log, binary = compile_cpp(cpp, use_metal_build=True)
    record["compile_s"] = time.perf_counter() - compiled
    (folder / "compile.log").write_text(log)
    if not ok:
        raise RuntimeError(f"编译失败，见 {folder / 'compile.log'}")
    tick = time.perf_counter()
    result = run_binary(binary, cwd=folder, timeout=600)
    record["binary_s"] = time.perf_counter() - tick
    record["dsl_to_output_s"] = time.perf_counter() - started
    (folder / "stdout.log").write_text(result["stdout"])
    (folder / "stderr.log").write_text(result["stderr"])
    d = parse_diag(result["stdout"])
    if result["returncode"] != 0 or result["timed_out"] or d is None:
        raise RuntimeError(f"执行失败，见 {folder}")
    record["diag"] = d
    if d["backend"] != backend or d["real_bytes"] != 4:
        raise ValueError("实际后端或浮点精度不符")
    if not d["converged"] or d["nonfinite_nodes"] or d["ndofs"] != (2*side+1)**2 * (side+1):
        raise ValueError("求解未收敛、温度非有限或自由度数不符")
    if d["rhs_l2"] <= 0 or not all(math.isfinite(d[k]) for k in
                                    ("rhs_l2", "true_residual_l2", "solve_ms")):
        raise ValueError("残差或计时无效")
    record["relative_residual"] = d["true_residual_l2"] / d["rhs_l2"]
    record.update(boundary_check(folder / "field.mesh", folder / "field.gf"))
    record["passed"] = all(record[k] <= LIMITS[k] for k in
                           ("relative_residual", "top_mean_error_K", "bottom_max_error_K"))


def measure_pair(out, raw, side, index, arms):
    folder = out / f"n{side}_r{index:02d}"
    folder.mkdir()
    pair = {"side": side, "repeat": index, "order": list(arms), "arms": {}, "passed": False}
    for backend in arms:
        arm = pair["arms"][backend] = {"passed": False}
        try:
            run_arm(folder / backend, raw, side, backend, arm)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            arm["error"] = str(exc)
        save(folder / "pair.json", pair)
    if all("relative_residual" in arm for arm in pair["arms"].values()):
        try:
            diff = score(folder / "cpu/field.gf", folder / "metal_uma/field.gf", probe=17)
            pair["field"] = asdict(diff)
            pair["passed"] = (all(arm["passed"] for arm in pair["arms"].values())
                              and diff.located == diff.probed == 17**3
                              and diff.rms <= LIMITS["rms_K"] and diff.max <= LIMITS["max_K"])
        except (OSError, RuntimeError, ValueError, SystemExit) as exc:
            pair["field_error"] = str(exc)
    save(folder / "pair.json", pair)
    return pair


def summarize(pairs, parse_s):
    result = []
    for side in sorted({p["side"] for p in pairs}):
        group = [p for p in pairs if p["side"] == side]
        row = {"side": side, "passed": sum(p["passed"] for p in group), "pairs": len(group)}
        if row["passed"] == len(group):
            for backend in ARMS:
                arms = [p["arms"][backend] for p in group]
                row[backend] = {key: statistics.median(a[key] for a in arms)
                                for key in ("compile_s", "binary_s", "dsl_to_output_s")}
                row[backend]["solve_s"] = statistics.median(a["diag"]["solve_ms"] for a in arms) / 1000
                if parse_s is not None:
                    row[backend]["shared_parse_plus_execution_s"] = parse_s + row[backend]["dsl_to_output_s"]
            row["speedup_cpu_over_metal"] = {
                key: row["cpu"][key] / row["metal_uma"][key] for key in row["cpu"]}
            row["worst_rms_K"] = max(p["field"]["rms"] for p in group)
            row["worst_max_K"] = max(p["field"]["max"] for p in group)
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dsl", type=Path, help="重放已保存的 DSL，跳过模型调用")
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32], help="偶数 n，网格 n×n×(n/2)")
    parser.add_argument("-k", "--repeats", type=int, default=3, help="各规模的成对重复数")
    parser.add_argument("--output-dir", type=Path, help="新的实验目录")
    args = parser.parse_args()
    if (args.repeats < 1 or len(set(args.sizes)) != len(args.sizes)
            or any(n < 2 or n % 2 for n in args.sizes)):
        parser.error("重复次数须为正，网格边长须为互不重复的正偶数")
    if os.getenv("AGENT_MFEM_BACKEND") or os.getenv("MFEM_DEVICE"):
        parser.error("请清除 AGENT_MFEM_BACKEND 与 MFEM_DEVICE，实验会显式设置两个后端")
    out = (args.output_dir or ROOT / "workspace/joint_heatsink" /
           datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"实验目录 {out}", flush=True)
    prompt = (CASE / "prompt.txt").read_text()
    contract = json.loads((CASE / "contract.json").read_text())
    (out / "prompt.txt").write_text(prompt)
    save(out / "contract.json", contract)
    report = {"status": "running", "limits": LIMITS, "exact_top_mean_K": exact_top_mean(),
              "sizes": args.sizes, "repeats": args.repeats, "parse": {}, "pairs": [],
              "platform": platform.platform(), "machine": platform.machine(),
              "prompt_sha256": sha(out / "prompt.txt"), "source_sha256": {
                  p.name: sha(p) for p in (Path(__file__), ROOT / "agent_mfem/dsl/render.py",
                                           ROOT / "agent_mfem/runner.py")}}
    save(out / "report.json", report)
    try:
        report["build"] = build_info()
        raw = asyncio.run(freeze(out, prompt, args.frozen_dsl, report["parse"]))
        save(out / "frozen.json", raw)
        report["dsl_sha256"] = sha(out / "frozen.json")
        differences = grade(raw, contract)
        report["contract_differences"] = differences
        if differences:
            raise ValueError(f"冻结 DSL 未通过需求验收：{list(differences)}")
        for j, side in enumerate(args.sizes):
            for i in range(args.repeats):
                order = ARMS if (i + j) % 2 == 0 else ARMS[::-1]
                pair = measure_pair(out, raw, side, i + 1, order)
                report["pairs"].append(pair)
                print(f"n={side} 第 {i+1} 对 {'PASS' if pair['passed'] else 'FAIL'}", flush=True)
                save(out / "report.json", report)
        report["summary"] = summarize(report["pairs"], report["parse"]["parse_s"])
        report["status"] = "pass" if all(p["passed"] for p in report["pairs"]) else "fail"
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
    save(out / "report.json", report)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
