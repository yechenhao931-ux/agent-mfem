"""Rebuild the case121 reference, validate wrong meshes, or audit natural-language trials."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_mfem.dsl import HeatDSL, build_mesh
from agent_mfem.dsl.mesh_build import gmsh_bin
from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp, probe_dsl
from scripts.case121_geometry import VOLUME, audit_mesh, dsl_checks
from scripts.compare_fields import score
from scripts.prepare_references import digest

CASE = ROOT / "case/case121"
EXAMPLE = ROOT / "examples/steady_heat_stacked_cavities_3d.json"
PROBE = 17
REF_LIMIT = 0.01
FIELD_LIMIT = 0.02
REFERENCE_FILES = ("ref.mesh", "ref.gf", "ref.meta")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def field_probes(gf):
    # Both columns pass through the overlapping footprints. The right column
    # is the 3D central image of the left, including the z coordinate.
    left_mm = [(15, 59, z) for z in (-5, 0, 4, 9, 16)]
    right_mm = [(60-x, 104-y, 12-z) for x, y, z in left_mm]
    holes_mm = [(-8, 32, z) for z in (-5, 6, 17)] + [(68, 72, z) for z in (-5, 6, 17)]
    ends_mm = [(-30, 51, 6), (90, 51, 6)]
    pts = [[x/1000 for x in row] for row in left_mm + right_mm + holes_mm + ends_mm]
    values = probe_field(gf.with_suffix(".mesh"), gf, pts, timeout=120)
    expected = [True, False, True, False, True]*2 + [False]*6 + [True, True]
    occupancy = [v is not None for v in values]
    ends = values[-2:]
    return {"occupancy_pass": occupancy == expected, "in_solid": occupancy,
            "end_temperatures_C": ends, "end_temperatures_pass": all(
                v is not None and abs(v-t) < 1e-4 for v, t in zip(ends, (10, 90)))}


def convert_and_audit(binary, msh, dest):
    subprocess.run([binary, "-m", msh, "-export", dest], check=True, timeout=120)
    return audit_mesh(dest)


def negative_controls(work, binary, dsl):
    reports = {}
    for label in ("omit_z_reflection", "thin_left_septum", "omit_rear_hole"):
        raw = dsl.normalized()
        boxes = {v["name"]: v for v in raw["domain"]["voids"]}
        if label == "omit_z_reflection":
            for dst, src in (("R_upper", "L_lower"), ("R_lower", "L_upper")):
                for end in ("min", "max"):
                    boxes[dst][end][2] = boxes[src][end][2]
        elif label == "thin_left_septum":
            for end in ("min", "max"):
                boxes["L_upper"][end][2] -= .001
        else:
            raw["domain"]["voids"].remove(boxes["B"])
        folder = work / label
        mesh = build_mesh(HeatDSL.model_validate(raw), folder)
        reports[label] = convert_and_audit(binary, mesh, folder/"actual.mesh")
    return reports


def prepare(work, binary):
    balances = {}
    for level, scale in (("base", "1"), ("fine", ".7")):
        folder = work / level
        folder.mkdir()
        mesh = folder / "reference.msh"
        subprocess.run([gmsh_bin(), str(CASE/"reference.geo"), "-3", "-format", "msh22",
                        "-clscale", scale, "-v", "2", "-o", mesh], check=True, timeout=180)
        balances[level] = json.loads(subprocess.check_output([binary, "-m", mesh], cwd=folder,
                                                              text=True, timeout=300))
    fine = work/"fine"
    delta = score(fine, work/"base", PROBE)
    reference_geometry = audit_mesh(fine/"ref.mesh")
    reference_probes = field_probes(fine/"ref.gf")
    dsl = HeatDSL.model_validate_json(EXAMPLE.read_text())
    candidate = work/"fixed_dsl"
    run = probe_dsl(dsl, candidate, dump_solution=True, timeout=180)
    if not run.ok or not run.diag["converged"] or run.diag["nonfinite_nodes"]:
        raise RuntimeError(run.compile_log or run.stderr or run.stdout)
    gf = candidate/(dsl.output.name + ".gf")
    positive = audit_mesh(gf.with_suffix(".mesh"))
    probes = field_probes(gf)
    field = score(fine, gf, PROBE)
    negatives = negative_controls(work, binary, dsl)
    raw = dsl.normalized()
    bc = raw["physics"]["boundary"]
    bc["top"], bc["bottom"] = bc["bottom"], bc["top"]
    wrong_face = HeatDSL.model_validate(raw)
    wrong_dir = work/"bottom_convection"
    wrong_solve = probe_dsl(wrong_face, wrong_dir, dump_solution=True, timeout=180)
    if not wrong_solve.ok or not wrong_solve.diag["converged"]:
        raise RuntimeError("Wrong-face control did not produce a converged field")
    wrong_gf = wrong_dir/(dsl.output.name + ".gf")
    wrong_bc = {"dsl": dsl_checks(raw), "mesh": audit_mesh(wrong_gf.with_suffix(".mesh")),
                "relative_max": score(fine, wrong_gf, PROBE).rel_max}
    preserved = all(abs(negatives[k]["solid_volume_m3"] - VOLUME) < 2e-11
                    for k in ("omit_z_reflection", "thin_left_septum"))
    ok = (delta.rel_max <= REF_LIMIT and field.rel_max <= FIELD_LIMIT
          and reference_geometry["pass"] and positive["pass"]
          and wrong_bc["mesh"]["pass"] and not wrong_bc["dsl"]["boundary"]
          and all(p["occupancy_pass"] and p["end_temperatures_pass"] for p in (reference_probes, probes))
          and all(dsl_checks(dsl.normalized()).values()) and preserved
          and all(not n["pass"] for n in negatives.values()))
    report = {"passed": ok, "llm_calls": 0, "base_and_fine_power_W": balances,
              "reference_refinement_max_K": delta.max, "reference_refinement_rms_K": delta.rms,
              "reference_refinement_relative_max": delta.rel_max, "reference_relative_limit": REF_LIMIT,
              "reference_geometry": reference_geometry, "reference_probes": reference_probes,
              "fixed_dsl_geometry": positive, "fixed_dsl_probes": probes,
              "fixed_dsl_relative_max": field.rel_max, "field_relative_limit": FIELD_LIMIT,
              "negative_controls": negatives, "two_controls_preserve_volume": preserved,
              "wrong_convection_face": wrong_bc}
    save(work/"verification.json", report)
    if not ok:
        raise ValueError(f"Reference or control validation failed: {work/'verification.json'}")
    for name in REFERENCE_FILES:
        path = CASE/name
        if not path.exists() or digest(path) != digest(fine/name):
            staged = path.with_suffix(path.suffix + ".tmp")
            shutil.copyfile(fine/name, staged)
            staged.replace(path)
    save(CASE/"reference.json", {
        "case": "case121", "problem": "steady_heat", "method": "Independent built-in Gmsh surface loops and MFEM P2",
        "mesh_size_m": {"base": .004, "exported": .0028}, "probe_per_axis": PROBE,
        "files_sha256": {n: digest(fine/n) for n in REFERENCE_FILES},
        "source_sha256": {n: digest(CASE/n) for n in ("prompt.txt", "reference.geo", "reference.cpp")},
        "reference_refinement_relative_max": delta.rel_max, "reference_refinement_max_K": delta.max,
        "balance": balances["fine"], "rebuild_command": "venv/bin/python scripts/verify_case121.py"})
    print(f"Reference and controls: PASS ({work/'verification.json'})", flush=True)


def parse_evidence(log):
    events, origins, refusals = Counter(), [], {}
    for line_no, line in enumerate(log.read_bytes().splitlines() if log.is_file() else [], 1):
        try:
            row = json.loads(line)
            events[row["event"]] += 1
            for call in (row.get("message") or {}).get("tool_calls") or []:
                fn = call["function"]
                if fn["name"] == "set_fields":
                    args = json.loads(fn["arguments"])
                    if isinstance(args, dict) and "origin" in args:
                        origins.append({"log_line": line_no, "origin_argument_m": args["origin"]})
            for msg in row.get("messages", []):
                body = msg.get("content")
                if msg.get("role") == "tool" and isinstance(body, str) and body.startswith("finalize 失败"):
                    refusals.setdefault(msg["tool_call_id"], {"log_line": line_no, "reason": body})
        except (ValueError, KeyError, TypeError):
            events["unreadable"] += 1
    return {"api_requests_logged": events["llm_request"], "api_responses_logged": events["llm_response"],
            "unreadable_log_rows": events["unreadable"], "origin_updates": origins,
            "observed_finalize_rejections": list(refusals.values()),
            "log_sha256": digest(log) if log.is_file() else None}


def audit_batch(batch, work, binary):
    experiment = json.loads((batch/"experiment.json").read_text())
    rows = json.loads((batch/"report.json").read_text())["runs"]
    if (experiment["prompt_sha256"] != digest(CASE/"prompt.txt")
            or digest(batch/"prompt.txt") != experiment["prompt_sha256"]
            or experiment["reference_files_sha256"] != {n: digest(CASE/n) for n in REFERENCE_FILES}
            or experiment["entry"] != "natural_language" or experiment["reference_tolerance"] != FIELD_LIMIT
            or experiment["probe"] != PROBE):
        raise ValueError("Batch prompt, reference or evaluation settings do not match case121")
    results = []
    for i, row in enumerate(rows, 1):
        run = batch/f"run{i:02d}"
        item = {"run": i, "flow": row["status"], "halt_reason": row.get("halt_reason"),
                "reference_status": row["reference_status"], "field_relative_max": (row["score"] or {}).get("rel_max"),
                "zz_status": (row.get("accuracy") or {}).get("status"), "repairs": row["attempts"],
                "parse_rounds": row.get("parse_rounds"), "parse_evidence": parse_evidence(run/"llm.jsonl"),
                "usage_complete": row.get("usage_complete"),
                "seconds": row["seconds"], "tokens": row.get("total_tokens")}
        for key, name in (("parsed", "parsed_dsl.json"), ("final", "healed.json")):
            p = run/name
            item[key] = dsl_checks(json.loads(p.read_text())) if p.exists() else None
        pairs = [p for p in run.glob("*.gf") if p.with_suffix(".mesh").is_file()]
        item["geometry_status"] = "incomplete"
        try:
            if len(pairs) == 1:
                result = audit_mesh(pairs[0].with_suffix(".mesh"))
                item["mesh"] = result
                item["probes"] = field_probes(pairs[0])
                item["geometry_status"] = "pass" if result["pass"] and item["probes"]["occupancy_pass"] else "fail"
            else:
                inputs = list(run.glob("*.msh"))
                if len(inputs) == 1:
                    item["gmsh_input"] = convert_and_audit(binary, inputs[0], work/f"input{i}.mesh")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            item.update(geometry_status="error", error=str(exc))
        item["passed"] = (row["status"] == "done" and row["reference_status"] == "PASS"
                          and item["geometry_status"] == "pass" and item["probes"]["end_temperatures_pass"]
                          and bool(item["final"] and all(item["final"].values())))
        save(run/"topology.json", item)
        results.append(item)
        print(f"{run.name}: actual mesh={item['geometry_status']}, field={row['reference_status']}, "
              f"initial DSL={item['parsed']}, overall={item['passed']}", flush=True)
    save(batch/"case121_results.json", {"prompt_sha256": experiment["prompt_sha256"],
         "reference_sha256": experiment["reference_files_sha256"], "model_alias": experiment["model_alias"],
         "temperature": experiment["temperature"], "accuracy_mode": experiment["accuracy_policy"]["mode"],
         "requested_runs": experiment["repeats"], "runs": results})
    return len(results) == experiment["repeats"] and all(r["passed"] for r in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent-runs", type=int, metavar="K")
    mode.add_argument("--audit-batch", type=Path, help="evaluate an existing repeat_case121 batch locally")
    args = parser.parse_args()
    if args.agent_runs is not None and args.agent_runs < 1:
        parser.error("--agent-runs requires a positive count")
    out = ROOT/"out"
    out.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="case121_", dir=out))
    shutil.copyfile(CASE/"reference.cpp", work/"reference.cpp")
    ok, log, binary = compile_cpp(work/"reference.cpp")
    if not ok:
        raise RuntimeError(log)
    if not args.agent_runs and not args.audit_batch:
        prepare(work, binary)
        return 0
    manifest = CASE/"reference.json"
    if not manifest.exists() or not all((CASE/n).exists() for n in REFERENCE_FILES):
        prepare(work, binary)
    info = json.loads(manifest.read_text())
    if info["files_sha256"] != {n: digest(CASE/n) for n in REFERENCE_FILES}:
        raise ValueError("case121 reference checksum mismatch")
    if info["source_sha256"] != {n: digest(CASE/n) for n in ("prompt.txt", "reference.geo", "reference.cpp")}:
        raise ValueError("case121 reference inputs have changed; rebuild the reference first")
    if args.audit_batch:
        return 0 if audit_batch(args.audit_batch.resolve(), work, binary) else 1
    batch = ROOT/"workspace/repeat_case121"/work.name
    proc = subprocess.run([sys.executable, str(ROOT/"scripts/repeat_case.py"), str(CASE),
                           "-k", str(args.agent_runs), "--temperature", "1.0", "--accuracy-mode", "report",
                           "--run-timeout", "300", "--tol", str(FIELD_LIMIT), "--probe", str(PROBE),
                           "--output-dir", str(batch)], cwd=ROOT)
    if (batch/"report.json").exists():
        passed = audit_batch(batch, work, binary)
        return proc.returncode or int(not passed)
    return proc.returncode or 1


if __name__ == "__main__":
    raise SystemExit(main())
