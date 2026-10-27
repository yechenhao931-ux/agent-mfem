"""Case115 solver/mesh repair and two-grid verification; scripted by default, --llm opts into API."""
import argparse
import asyncio
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_mfem.dsl import HeatDSL
from agent_mfem.probe import probe_field, sample_grid
from agent_mfem.result_review import ReviewDecision, ReviewPolicy, run_result_review, save

POLICY = ReviewPolicy(allow_mesh_changes=True, max_repairs=4, max_iterations=5000,
                      max_spatial_checks=3, spatial_max_delta_K=.1)


async def experiment(work: Path, *, llm=None):
    dsl = HeatDSL.model_validate_json((ROOT/"examples/steady_heat_thin_strip_2d.json").read_text())
    save(work/"protocol.json", {"entry": "fixed_initial_dsl", "pre_run_sanity_repair": False,
        "decision_source": "llm" if llm is not None else "scripted_mechanism_test",
        "reference_visible_to_llm": False, "policy": POLICY.model_dump()})
    actions = iter([
        ("repair_solver", {"solver": {"max_iter": 5000}}),
        ("repair_solver", {"solver": {"type": "gmres", "max_iter": 5000}}),
        ("repair_mesh", {"mesh_resolution": [400, 1], "solver": {"type": "cg", "max_iter": 5000}}),
        ("repair_mesh", {"mesh_resolution": [200, 1], "solver": {"type": "cg", "max_iter": 5000}}),
        ("accept", {}),
    ])
    async def scripted(*args):
        action, patch = next(actions)
        return ReviewDecision(action=action, reason="offline scripted mechanism test, not LLM discovery",
                              evidence_ids=["E_attempt"], expected_effect="test recovery and verification", **patch)
    result = await run_result_review(dsl, work/"review", policy=POLICY, llm=llm,
        reviewer=scripted if llm is None else None, name="solver")
    # Independent benchmark scoring only after the agent stops. Never sent to it.
    if result["accepted_round"] is not None:
        folder = work/"review"/result["rounds"][result["accepted_round"]]["directory"]
        points = sample_grid(dsl.domain.size, 81, origin=dsl.domain.origin)
        a = probe_field(folder/"case115.mesh", folder/"case115.gf", points, timeout=120)
        b = probe_field(ROOT/"case/case115/ref.mesh", ROOT/"case/case115/ref.gf", points, timeout=120)
        import math
        if any(v is None or not math.isfinite(v) for v in [*a, *b]):
            raise ValueError("missing/nonfinite oracle samples")
        delta = max(abs(x-y) for x,y in zip(a,b))
        result["posthoc_reference"] = {"max_error_K": delta, "limit_K": .4, "passed": delta <= .4,
                                      "visible_to_reviewer": False}
    save(work/"result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="Use configured remote LLM; no prescribed repair sequence")
    args = parser.parse_args()
    (ROOT/"out").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case115_mesh_review_", dir=ROOT/"out"))
    print(f"Artifacts: {work}", flush=True)
    if args.llm:
        from agent_mfem.llm import LLMClient
        from agent_mfem.observability import RunLogger
        from scripts.repeat_case import _load_env
        _load_env()
        with RunLogger(path=work/"llm") as logger:
            result = asyncio.run(experiment(work, llm=LLMClient(logger=logger)))
            result["usage"] = logger.usage_summary()
            save(work/"result.json", result)
    else:
        result = asyncio.run(experiment(work))
    print(f"{result['status']}: {result['reason']}; spatial_checks={result['spatial_checks']}")
    return 0 if result["status"] == "accepted" and result.get("posthoc_reference", {}).get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
