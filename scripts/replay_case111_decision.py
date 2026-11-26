"""Replay the archived case111 P3 decision. Default: three local MFEM solves, no model calls."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_mfem.accuracy import (AccuracyPolicy, AccuracyResult, allowed_candidates, assess,
                                 constrain_policy, diagnosis, validate_candidate)
from agent_mfem.agent.dsl_fixer import apply_patch, repair
from agent_mfem.diagnose import phys_check
from agent_mfem.dsl import HeatDSL
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.runner import probe_dsl
from scripts.run_case111_adaptive import save
from scripts.verify_electronics_cases import compare, sample_points

FIXTURE = ROOT / "benchmark/replays/case111_p3.json"
ARMS = ("current_only", "with_history")
ACTION = {"numerics.fem.order": "p", "domain.mesh.refine": "h"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_decision():
    fixture = json.loads(FIXTURE.read_text())
    for name, expected in fixture["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Archived input changed: {name}")
    intent = (ROOT / "case/case111/prompt.txt").read_text()
    policy = constrain_policy(AccuracyPolicy(**fixture["policy"]), intent)
    current = fixture["history"][-1]
    base = HeatDSL.from_dict(current["dsl"])
    candidates = allowed_candidates(base, current["ndofs"], policy)
    if candidates != fixture["candidates"] or "proposal" in current:
        raise ValueError("Decision differs from the archived pre-action state")
    return fixture, base, intent, policy


def decision_views(fixture):
    history = fixture["history"]
    accuracy = AccuracyResult(**history[-1]["accuracy"])
    # The current row contains the hotspot map and observed DOFs in both arms.
    return {arm: diagnosis(accuracy, fixture["candidates"], rows)
            for arm, rows in zip(ARMS, (history[-1:], history))}


def branch_models(base, candidates):
    branches = {"baseline": base}
    for candidate in candidates:
        path = candidate["path"]
        raw, errors = apply_patch(base.normalized(), [(path, candidate["value"])], [path])
        if errors:
            raise ValueError(errors)
        after = HeatDSL.from_dict(raw)
        errors = validate_candidate(base, after, candidates)
        if errors:
            raise ValueError(errors)
        branches[ACTION[path]] = after
    return branches


async def sample(work, pairs, fixture, base, intent, branches):
    views = decision_views(fixture)
    model = LLMClient(temperature=1., extra_body={"thinking": {"type": "disabled"}})
    if urlsplit(model._base_url or "").hostname != "chat.ecnu.edu.cn" or model.model != "ecnu-max":
        raise ValueError("This replay protocol requires the ECNU ecnu-max endpoint")
    client = model._ensure_client().with_options(max_retries=0, timeout=90.)
    model._client = client
    samples = []
    try:
        for pair in range(1, pairs + 1):
            for arm in (ARMS if pair % 2 else ARMS[::-1]):
                name = f"pair{pair:02d}_{arm}"
                row = {"pair": pair, "arm": arm, "log": f"{name}.jsonl"}
                with RunLogger(path=work / name) as logger:
                    model.logger = logger
                    started = time.monotonic()
                    try:
                        res = await repair(model, base, views[arm], intent=intent, max_rounds=1,
                                           candidate_validator=lambda d: validate_candidate(base, d, fixture["candidates"]))
                        row.update(action=next((k for k in ("p", "h") if res.dsl == branches[k]), "invalid"),
                                   changes=res.changes, rationale=res.rationale, error=res.error)
                    except Exception as exc:
                        row.update(action="error", error=f"{type(exc).__name__}: {exc}")
                    row.update(seconds=time.monotonic()-started, usage=logger.usage_summary())
                samples.append(row)
                save(work / "samples.json", samples)
                print(f"{name}: {row['action']} ({row['usage']['total_tokens']} tokens)", flush=True)
    finally:
        await client.close()
    return samples


def solve_branch(work, dsl, policy, reference, mesh_hash):
    # Only the local runner needs an absolute geometry path. Preserve the frozen decision input.
    raw = dsl.normalized()
    raw["domain"]["mesh"]["geo_file"] = str(ROOT / raw["domain"]["mesh"]["geo_file"])
    dsl = HeatDSL.from_dict(raw)
    started = time.monotonic()
    report = probe_dsl(dsl, work, name="solver", timeout=300., dump_solution=True,
                       estimate_error=True, max_dofs=policy.max_dofs)
    row = {"runner_seconds": time.monotonic()-started, "solver_ok": report.ok}
    save(work / "run_report.json", asdict(report))
    save(work / "dsl.json", dsl.normalized())
    if not report.ok:
        raise RuntimeError(f"Solver stopped at {report.phase}; see {work}/run_report.json")
    if digest(work / "mesh.msh") != mesh_hash:
        raise ValueError("Generated base mesh differs from the archived P3 input")
    check = phys_check(report.diag, dsl)
    if not check.ok:
        raise ValueError(check.failures)
    acc = assess(dsl, report.diag, policy)
    if acc.relative_indicator is None:
        raise ValueError(acc.reason)
    field = work / "case111.gf"
    errors = compare(110, sample_points(110, [.05, .04, .018]), reference, field)
    row.update(order=dsl.numerics.fem.order, refine=dsl.domain.mesh.refine,
               ndofs=report.diag["ndofs"], zz=acc.relative_indicator, zz_status=acc.status,
               field_sha256=digest(field), reference_error=errors)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-arm", type=int, default=0,
                        help="ECNU one-shot decisions per arm, alternating pair order (default 0)")
    parser.add_argument("--reference-version", choices=("v1", "v2"), default="v1",
                        help="v1 reproduces the archived scores; v2 uses the finer reference")
    args = parser.parse_args()
    if args.samples_per_arm < 0:
        parser.error("sample count must be nonnegative")
    fixture, base, intent, policy = load_decision()
    branches = branch_models(base, fixture["candidates"])
    reference = ROOT / "case/case110/ref.gf"
    if args.reference_version == "v1":
        ref_record = json.loads((ROOT / "docs/results/case111_adaptive_run.json").read_text())["reference"]
        archived = ROOT / "workspace/reference_versions" / ref_record["sha256"]["ref.gf"] / "case/case110/ref.gf"
        if archived.is_file():
            reference = archived
    else:
        manifest = json.loads((ROOT / "benchmark/references/v2.json").read_text())
        ref_record = {"case": 110, "scope": "Same physics, independent h=0.9 mm numerical P2 reference",
                      "sha256": manifest["cases"]["case110"]["sha256"]}
    ref_record = {**ref_record, "version": args.reference_version}
    for name, expected in ref_record["sha256"].items():
        file = reference.parent / name
        if not file.exists() or digest(file) != expected:
            parser.error(f"Missing or changed frozen reference {file}; see docs/ACCURACY_STRATEGIES.md")
    parent = ROOT / "workspace/decision_replay"
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case111_", dir=parent))
    print(work, flush=True)
    sources = [FIXTURE, Path(__file__), ROOT / "agent_mfem/accuracy.py", ROOT / "agent_mfem/agent/dsl_fixer.py",
               ROOT / "agent_mfem/runner.py", ROOT / "scripts/verify_electronics_cases.py"]
    protocol = {"case": "case111", "decision": "P3/unrefined", "source": fixture["source"],
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
                "reference": ref_record, "policy": policy.model_dump(), "candidates": fixture["candidates"],
                "samples_per_arm": args.samples_per_arm, "pair_order": "alternate, current_only first in odd pairs",
                "model": "ecnu-max", "temperature": 1., "thinking": "disabled", "max_requests_per_sample": 1}
    save(work / "protocol.json", protocol)
    samples = asyncio.run(sample(work, args.samples_per_arm, fixture, base, intent, branches)) if args.samples_per_arm else []
    results = {"counts": {arm: dict(Counter(s["action"] for s in samples if s["arm"] == arm)) for arm in ARMS},
               "branches": {}}
    for name, dsl in branches.items():
        try:
            row = solve_branch(work / name, dsl, policy, reference, fixture["base_mesh_sha256"])
        except Exception as exc:
            row = {"error": f"{type(exc).__name__}: {exc}"}
        results["branches"][name] = row
        print(name, row, flush=True)
        save(work / "result.json", results)
    return int(any("error" in r for r in results["branches"].values())
               or any(s["action"] in ("invalid", "error") for s in samples))


if __name__ == "__main__":
    sys.exit(main())
