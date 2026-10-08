"""Case100 pilot of external acceptance: DSL requirements, execution and field accuracy.

Default: check DSL only, report remaining checks as not_run (overall incomplete).
--run: re-execute that DSL in a new directory, without LLM calls or repairs.
Exit codes: 0 pass, 1 fail, 2 evaluation/input error, 3 incomplete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.evaluation import (
    CASE100_CONTRACT, check_requirements, check_result, equal, load_contract, overall,
)
from agent_mfem.runner import is_built, mfem_dir, probe_dsl
from scripts.compare_fields import FieldCoverageMismatch, _read_meta, score

EXIT_CODES = {"pass": 0, "fail": 1, "error": 2, "incomplete": 3}


def execution_check(report, expected_time: float) -> dict:
    if not report.ok or report.phase != "done":
        return check_result("execution", "execution", "fail", actual=asdict(report),
                            message="compile/run did not complete successfully")
    diag = report.diag or {}
    keys = ("converged", "nonfinite_nodes", "t_final", "T_min", "T_max", "T_mean")
    if any(k not in diag for k in keys):
        return check_result("execution", "execution", "error", actual=diag,
                            message="required solver diagnostics missing")
    passed = (diag["converged"] is True and diag["nonfinite_nodes"] == 0
              and equal(diag["t_final"], expected_time)
              and all(isinstance(diag[k], (int, float)) and math.isfinite(diag[k])
                      for k in ("T_min", "T_max", "T_mean")))
    return check_result("execution", "execution", "pass" if passed else "fail", actual=diag,
                        message="all time steps converged, finite final temperatures, requested final time")


def output_check(pvd: Path, expected_times: list[float]) -> dict:
    try:
        datasets = ET.parse(pvd).getroot().findall("./Collection/DataSet")
        times = [float(d.attrib["timestep"]) for d in datasets]
        # Check both collection entries and the referenced VTK pieces.
        for dataset in datasets:
            pvtu = pvd.parent / dataset.attrib["file"]
            pieces = ET.parse(pvtu).getroot().findall(".//Piece")
            if not pieces or any(not (pvtu.parent / p.attrib["Source"]).is_file() for p in pieces):
                raise ValueError(f"missing VTK pieces: {pvtu}")
        return check_result("output.series", "output", "pass" if equal(times, expected_times) else "fail",
                            expected=expected_times, actual=times)
    except (OSError, ValueError, KeyError, ET.ParseError) as exc:
        return check_result("output.series", "output", "error", message=str(exc))


def field_check(reference: Path, candidate: Path, spec) -> dict:
    try:
        for gf in (reference, candidate):
            for path in (gf, gf.with_suffix(".mesh"), gf.with_suffix(".meta")):
                if not path.is_file():
                    raise OSError(f"missing field artifact: {path}")
            meta = _read_meta(gf)
            if not meta or meta.get("problem") != "transient_heat" or "t_end" not in meta:
                raise ValueError(f"missing transient time metadata: {gf}")
            if not equal(float(meta["t_end"]), spec.time_s):
                return check_result("field.final", "numerical", "error",
                                    message=f"field timestamp does not match {spec.time_s} s: {gf}")
        result = score(reference, candidate, spec.probe_per_axis)
        if not all(math.isfinite(v) for v in (result.rms, result.max, result.span)) or result.span <= 0:
            raise ValueError("nonfinite scores or zero reference span; cannot normalize error")
        return check_result("field.final", "numerical",
                            "pass" if result.rel_max <= spec.max_relative_error else "fail",
                            expected={"max_relative_error": spec.max_relative_error},
                            actual={**asdict(result), "relative_max": result.rel_max, "relative_rms": result.rel_rms})
    except FieldCoverageMismatch as exc:
        return check_result("field.final", "numerical", "fail", message=str(exc))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, SystemExit) as exc:
        return check_result("field.final", "numerical", "error", message=str(exc))


def evaluate(dsl_path: Path, contract_path: Path, out: Path, *, run: bool = False) -> dict:
    """Evaluate a DSL snapshot, never infer historical run success from stale fields."""
    out.mkdir(parents=True, exist_ok=False)
    checks = []
    report = {"schema_version": 1, "case_id": None, "mode": "reexecute_dsl" if run else "requirements_only",
              "llm_calls": 0, "checks": checks, "artifacts": {}, "limitations": []}
    try:
        contract_bytes = contract_path.read_bytes()
        contract = load_contract(contract_path)
        raw_bytes = dsl_path.read_bytes()
        (out / "contract.json").write_bytes(contract_bytes)
        (out / "input.json").write_bytes(raw_bytes)
        report.update(case_id=contract.case_id, problem_family=contract.problem_family,
                      contract_sha256=hashlib.sha256(contract_bytes).hexdigest(),
                      input_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                      threshold_status=contract.numerical.threshold_status,
                      limitations=contract.limitations)
        dsl, requirement_checks = check_requirements(json.loads(raw_bytes), contract)
        checks.extend(requirement_checks)
        pending = [check_result("execution", "execution", "not_run"),
                   check_result("output.series", "output", "not_run"),
                   check_result("field.final", "numerical", "not_run")]
        checks.extend(pending)
        if run and dsl is not None and overall(requirement_checks) == "pass":
            if not is_built(mfem_dir()):
                raise RuntimeError(f"MFEM is not built at {mfem_dir()}")
            # Output labels are unconstrained semantically, but must remain local filenames.
            for label in (dsl.output.name, dsl.domain.mesh.msh_file):
                if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", label):
                    raise ValueError("re-execution requires simple local output/mesh filenames")
            work = out / "run"
            result = probe_dsl(dsl, work, name="candidate", timeout=600, dump_solution=True)
            (out / "run_report.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
            pending[0].update(execution_check(result, contract.numerical.time_s))
            if result.ok:
                pending[1].update(output_check(work / dsl.output.name / f"{dsl.output.name}.pvd", contract.output_times_s))
                reference = (contract_path.parent / contract.numerical.reference_gf).resolve()
                candidate = work / f"{dsl.output.name}.gf"
                report["artifacts"] = {"reference": str(reference), "candidate": str(candidate)}
                for role, gf in (("reference", reference), ("candidate", candidate)):
                    for path in (gf, gf.with_suffix(".mesh"), gf.with_suffix(".meta")):
                        if path.is_file():
                            report["artifacts"][f"{role}_{path.suffix[1:]}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                pending[2].update(field_check(reference, candidate, contract.numerical))
        elif run:
            for item in pending:
                item["message"] = "not run because DSL requirements failed"
    except (OSError, ValueError, RuntimeError, TypeError, subprocess.SubprocessError) as exc:
        checks.append(check_result("evaluation.inputs_or_environment", "evaluation", "error", message=str(exc)))
    report["overall"] = overall(checks)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=CASE100_CONTRACT)
    parser.add_argument("--dsl", type=Path, required=True, help="parsed/healed DSL snapshot, never sent to an LLM")
    parser.add_argument("--run", action="store_true", help="compile and re-solve in a fresh directory; no repair")
    args = parser.parse_args()
    parent = ROOT / "workspace" / "acceptance"
    parent.mkdir(parents=True, exist_ok=True)
    # mkdtemp allocates the parent; evaluate creates its new evaluation child.
    out = Path(tempfile.mkdtemp(prefix="run_", dir=parent)) / "evaluation"
    print(f"验收报告目录: {out}", flush=True)
    report = evaluate(args.dsl.resolve(), args.contract.resolve(), out, run=args.run)
    counts = {s: sum(c["status"] == s for c in report["checks"]) for s in ("pass", "fail", "error", "not_run")}
    print(f"{report['case_id']}: {report['overall'].upper()} {counts}")
    if report.get("threshold_status") == "engineering_demo_not_calibrated":
        print("注意：数值阈值为未标定的工程示例值，PASS 仅表示满足当前契约。")
    for item in report["checks"]:
        if item["status"] != "pass":
            print(f"  {item['status']}: {item['name']} expected={item['expected']} actual={item['actual']} {item['message']}")
    print(f"JSON: {out / 'report.json'}")
    return EXIT_CODES[report["overall"]]


if __name__ == "__main__":
    raise SystemExit(main())
