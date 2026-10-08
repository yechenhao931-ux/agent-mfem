"""Grade case100 DSL semantics, or collect NL parses BEFORE the repair pipeline.

No computed temperature field is graded here. PASS means the DSL meets the written contract,
not that a solve or a repair succeeded. Gold values never enter the parser prompt.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.evaluation import check_requirements, load_contract  # noqa: E402

_CONTRACT = load_contract()
HOLES = next(r.expected for r in _CONTRACT.requirements if r.field == "domain.void_boxes")


def grade(raw: dict) -> dict:
    """Compatibility report backed by the same contract as accept_case.py."""
    dsl, checks = check_requirements(raw, _CONTRACT)
    issues = [{"category": c["category"], "field": c["name"],
               "expected": c["expected"], "actual": c["actual"], "error": c["message"]}
              for c in checks if c["status"] != "pass"]
    return {"schema_valid": dsl is not None,
            "physics_passed": dsl is not None and not any(i["category"] == "physics" for i in issues),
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
