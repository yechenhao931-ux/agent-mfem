"""Grade case100 DSL semantics, or collect NL parses BEFORE the repair pipeline.

No numerical field is graded here. PASS means the DSL meets the written contract,
not that a solve or a repair succeeded. Gold values never enter the parser prompt.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.dsl import HeatDSL  # noqa: E402

# Independently transcribed from prompt.txt, not extracted by the tested LLM.
HOLES = [
    [0.04, 0.02, 0, 0.06, 0.05, 0.02],
    [0.09, 0.055, 0, 0.11, 0.085, 0.02],
    [0.14, 0.025, 0, 0.16, 0.055, 0.02],
]


def _equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (list, tuple)):
        return (isinstance(actual, (list, tuple)) and len(actual) == len(expected)
                and all(_equal(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        return (isinstance(actual, (float, int)) and not isinstance(actual, bool)
                and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12))
    return actual == expected


def grade(raw: dict) -> dict:
    """Return all detected deviations; leave the submitted DSL untouched."""
    try:
        dsl = HeatDSL.from_dict(copy.deepcopy(raw))
    except (ValidationError, TypeError) as exc:
        return {"schema_valid": False, "physics_passed": False, "passed": False,
                "issues": [{"category": "schema", "field": "dsl", "error": str(exc)}]}

    issues = []

    def check(field, actual, expected, category="physics"):
        if not _equal(actual, expected):
            issues.append({"category": category, "field": field,
                           "expected": expected, "actual": actual})

    check("problem.type", dsl.problem.type, "transient_heat")
    check("domain.dim", dsl.domain.dim, 3)
    check("domain.size", dsl.domain.size, [0.2, 0.1, 0.02])
    check("domain.origin", dsl.domain.origin, [0, 0, 0])
    # Names and insertion order are not physical requirements.
    check("domain.voids", sorted([v.min + v.max for v in dsl.domain.voids]), HOLES)
    check("physics.regions.count", len(dsl.physics.regions), 1)
    for i, region in enumerate(dsl.physics.regions):
        for field, value in [("conductivity", 50), ("density", 7850),
                             ("specific_heat", 460), ("source", 0)]:
            check(f"physics.regions[{i}].{field}", getattr(region, field), value)
        if region.box is not None:
            check(f"physics.regions[{i}].box", region.box, [0, 0, 0, 0.2, 0.1, 0.02])
    check("physics.source.type", dsl.physics.source.type, "constant")
    check("physics.source.value", getattr(dsl.physics.source, "value", None), 0)
    check("physics.surface_sources.count", len(dsl.physics.surface_sources), 0)
    check("physics.initial_temperature", dsl.physics.initial_temperature, 20)
    for face, bc in dsl.physics.boundary.items():
        expected_type = "dirichlet" if face in ("left", "right") else "neumann"
        check(f"physics.boundary.{face}.type", bc.type, expected_type)
        field, value = (("temperature", 100 if face == "left" else 20)
                        if expected_type == "dirichlet" else ("flux", 0))
        check(f"physics.boundary.{face}.{field}", getattr(bc, field, None), value)
    step = dsl.numerics.time
    check("numerics.time.t_end", step.t_end if step else None, 200)
    check("numerics.time.dt", step.dt if step else None, 1, "numerics")
    check("numerics.time.scheme", step.scheme if step else None, "backward_euler", "numerics")
    check("numerics.fem.order", dsl.numerics.fem.order, 1, "numerics")
    for field, value in [("backend", "gmsh"), ("geometry", "generate"), ("element", "tet"),
                         ("resolution", [40, 20, 4]), ("refine", 0)]:
        check(f"domain.mesh.{field}", getattr(dsl.domain.mesh, field), value, "numerics")
    # A requested ten-second output interval is not an arbitrary output filename.
    interval = step.dt * dsl.output.save_every if step and dsl.output.save_every else None
    check("output.interval_seconds", interval, 10, "output")
    return {"schema_valid": True,
            "physics_passed": not any(i["category"] == "physics" for i in issues),
            "passed": not issues, "issues": issues}


class UnexpectedQuestion(RuntimeError):
    """This complete-NL benchmark supplies no extra facts or default authority."""


async def sample(args) -> int:
    from agent_mfem.agent.intent_parser import parse_intent
    from agent_mfem.llm import LLMClient
    from agent_mfem.observability import RunLogger

    prompt = (ROOT / "case" / "case100" / "prompt.txt").read_text()
    out = ROOT / "workspace" / "case100_parse" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out / "prompt.txt").write_text(prompt)
    results = []
    for i in range(1, args.repeats + 1):
        work = out / f"run{i:02d}"
        work.mkdir()
        questions = []

        def ask_user(items):
            questions.extend(items)
            raise UnexpectedQuestion("NL is complete; no additional information is supplied")

        row = {"run": i, "checkpoint": "post_parse_pre_sanity", "passed": False}
        start = time.monotonic()
        with RunLogger(work / "llm") as logger:
            llm = LLMClient(temperature=args.temperature, logger=logger)
            row.update(model=llm.model, temperature=llm.temperature)
            try:
                parsed = await asyncio.wait_for(
                    parse_intent(llm, prompt, ask_user=ask_user), timeout=args.timeout)
                raw = parsed.dsl.normalized()
                (work / "parsed.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
                row.update(status="parsed", parse_rounds=parsed.rounds,
                           assumptions=parsed.assumptions, **grade(raw))
            except UnexpectedQuestion as exc:
                row.update(status="unexpected_question", error=str(exc))
            except Exception as exc:  # Preserve every trial, including API/parse failures.
                row.update(status="parse_or_api_error", error=f"{type(exc).__name__}: {exc}")
            row.update(logger.usage_summary())
        row.update(questions=questions, seconds=time.monotonic() - start)
        (work / "assessment.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        results.append(row)
        # Save after every trial so an interruption cannot erase completed trials.
        (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print(f"{i}/{args.repeats}: {row['status']} — "
              f"{'PASS' if row['passed'] else 'FAIL'}", flush=True)
        for issue in row.get("issues", []):
            print(f"  {issue['field']}: {issue.get('actual')} -> expected {issue.get('expected')}")
    passed = sum(r["passed"] for r in results)
    parsed_count = sum(r["status"] == "parsed" for r in results)
    counts = {status: sum(r["status"] == status for r in results)
              for status in ("parsed", "unexpected_question", "parse_or_api_error")}
    print(f"Trials: {len(results)}; outcomes: {counts}")
    rate = f"{passed}/{parsed_count}" if parsed_count else "N/A (no parsed DSL)"
    print(f"DSL contract pass among obtained DSLs: {rate} (not a solve/repair success rate)")
    print(f"Saved: {out}")
    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dsl", nargs="?", type=Path, help="Existing parsed/healed DSL JSON; no LLM calls")
    parser.add_argument("--sample", action="store_true", help="Call the LLM and freeze pre-repair parses")
    parser.add_argument("-k", "--repeats", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=180, help="Per-parse timeout in seconds")
    args = parser.parse_args()
    if args.sample == (args.dsl is not None):
        parser.error("Choose a DSL path OR --sample")
    if args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Repeats and timeout must be positive")
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2:
        parser.error("Temperature must be finite and between 0 and 2")
    if args.sample:
        return asyncio.run(sample(args))
    try:
        result = grade(json.loads(args.dsl.read_text()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
