"""Run the locked case119 and its adjustable-dt variant, then score both offline."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from agent_mfem.flow.pipeline import run_repair_loop
from agent_mfem.dsl import HeatDSL


async def trial(target, joint=False):
    (ROOT / "workspace").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="case119_temporal_", dir=ROOT / "workspace"))
    print(root, flush=True)
    prompt = (ROOT / "case/case119/prompt.txt").read_text()
    initial = HeatDSL.model_validate_json((ROOT / "examples/transient_heat_time_boundary_3d.json").read_text())
    results = {}
    arms = ("fixed", "adjustable", "joint") if joint else ("fixed", "adjustable")
    for name in arms:
        work = root / name
        policy = AccuracyPolicy(mode="adaptive" if name == "joint" else "report", strategy="p_first",
                                temporal_target_k=target, temporal_adapt=True)
        if name == "fixed":
            policy = constrain_policy(policy, prompt)
        state = await run_repair_loop(initial, None, work, dump_solution=True, accuracy_policy=policy)
        (work / "healed.json").write_text(state["dsl"].model_dump_json(indent=2))
        results[name] = dict(status=state["status"], reason=state.get("halt_reason"),
                             dt_s=state["dsl"].numerics.time.dt, comparisons=state.get("temporal_history", []),
                             spatial_zz=state["accuracy"].relative_indicator if state.get("accuracy") else None,
                             spatial_mode=policy.mode, spatial_target=policy.relative_target,
                             fem_order=state["dsl"].numerics.fem.order,
                             solver_runs=len(state.get("numerical_history", [])))
        print(name, results[name], flush=True)

    # External validation only after both decisions and artifact selections are final.
    from agent_mfem.acceptance_artifacts import read_series, read_vtu
    from scripts.case119_reference import temperatures
    from scripts.verify_case119 import POINTS, sample
    for name, row in results.items():
        work = root / name
        pvd = work / initial.output.name / (initial.output.name + ".pvd")
        frames = read_series(work, pvd)
        errors = []
        for t, parts in frames:
            for part in parts:
                xyz, values, _ = read_vtu(part)
                coords = np.asarray(xyz).reshape(-1, 3)
                # The analytic rod solution depends only on x.
                x, indices = np.unique(coords[:, 0], return_inverse=True)
                line = np.column_stack((x, np.zeros((len(x), 2))))
                delta = np.abs(np.asarray(values) - temperatures(line, t)[indices])
                errors.append((float(delta.max()), t))
        error, worst = max(errors)
        row["oracle"] = dict(saved_frames=len(frames), saved_frame_max_k=error, worst_time_s=worst,
                             final_dense_max_k=float(np.abs(sample(work, initial.output.name) - temperatures(POINTS)).max()))
    report = root / "trial.json"
    report.write_text(json.dumps(dict(temporal_target_k=target, llm_calls=0,
                                      results=results), indent=2, allow_nan=False) + "\n")
    print(report, flush=True)
    for name, row in results.items():
        print(name, row["oracle"])
    fixed = results["fixed"]
    locked_ok = (fixed["dt_s"] == initial.numerics.time.dt and
                 (fixed["status"] == "done" or fixed["reason"] == "temporal_target_unmet_at_requested_dt"))
    return int(not locked_ok or any(results[arm]["status"] != "done" for arm in arms if arm != "fixed"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-k", type=float, default=0.03)
    parser.add_argument("--joint", action="store_true", help="额外运行 ZZ 和时间步检查均须达标的组")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(trial(args.target_k, args.joint)))
