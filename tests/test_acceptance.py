"""Unified acceptance must not confuse DSL validity, run success and field accuracy."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from agent_mfem.evaluation import (
    AcceptanceContract, CASE100_CONTRACT, check_requirements, check_result, load_contract, overall,
)
from agent_mfem.runner import RunReport
from scripts.accept_case import evaluate, execution_check, field_check, output_check
from scripts.compare_fields import FieldCoverageMismatch, Score

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples/transient_heat_multi_through_holes_3d.json"


def run_report(**updates):
    diag = {"converged": True, "nonfinite_nodes": 0, "t_final": 200,
            "T_min": 20, "T_max": 100, "T_mean": 60}
    diag.update(updates)
    return RunReport(True, "done", True, "", 0, False, "", "", diag)


class AcceptanceContractTest(unittest.TestCase):
    def test_invalid_contracts_rejected(self):
        base = load_contract().model_dump()
        for fault in ("extra", "even_probe", "negative_tolerance", "nan_tolerance", "duplicate", "times", "choices"):
            raw = copy.deepcopy(base)
            if fault == "extra":
                raw["typo"] = 1
            elif fault == "even_probe":
                raw["numerical"]["probe_per_axis"] = 24
            elif fault == "negative_tolerance":
                raw["numerical"]["max_relative_error"] = -1
            elif fault == "nan_tolerance":
                raw["numerical"]["max_relative_error"] = float("nan")
            elif fault == "duplicate":
                raw["requirements"].append(raw["requirements"][0])
            elif fault == "times":
                raw["output_times_s"][-1] = 199
            else:
                raw["requirements"][0]["op"] = "one_of"
            with self.subTest(fault=fault), self.assertRaises(ValidationError):
                AcceptanceContract.model_validate(raw)

    def test_criteria_come_from_contract_not_hardcoded_gold(self):
        raw = json.loads(EXAMPLE.read_text())
        contract = load_contract()
        next(r for r in contract.requirements if r.field == "physics.regions.0.conductivity").expected = 40
        _, checks = check_requirements(raw, contract)
        failed = [c for c in checks if c["status"] == "fail"]
        self.assertEqual([c["name"] for c in failed], ["physics.regions.0.conductivity"])
        self.assertEqual((failed[0]["expected"], failed[0]["actual"]), (40, 50))

    def test_status_aggregation(self):
        for states, expected in ((["pass"], "pass"), (["pass", "not_run"], "incomplete"),
                                 (["fail", "not_run"], "fail"), (["error", "fail"], "error")):
            self.assertEqual(overall([check_result("x", "x", s) for s in states]), expected)
        self.assertEqual(overall([]), "incomplete")


class AcceptanceEvidenceTest(unittest.TestCase):
    def test_execution_is_not_just_done(self):
        self.assertEqual(execution_check(run_report(), 200)["status"], "pass")
        for update in ({"converged": False}, {"t_final": 100}, {"nonfinite_nodes": 1},
                       {"T_mean": float("nan")}):
            result = execution_check(run_report(**update), 200)
            self.assertEqual(result["status"], "fail")
            json.dumps(result, allow_nan=False)
        missing = run_report()
        del missing.diag["converged"]
        self.assertEqual(execution_check(missing, 200)["status"], "error")
        failed = run_report()
        failed.ok, failed.phase = False, "compile"
        self.assertEqual(execution_check(failed, 200)["status"], "fail")

    def test_actual_output_times_and_piece_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pvd = root / "result.pvd"
            pvd.write_text('<VTKFile><Collection><DataSet timestep="0" file="data.pvtu"/>'
                           '<DataSet timestep="200" file="data.pvtu"/></Collection></VTKFile>')
            (root / "data.pvtu").write_text('<VTKFile><PUnstructuredGrid><Piece Source="piece.vtu"/>'
                                          '</PUnstructuredGrid></VTKFile>')
            (root / "piece.vtu").write_text("test")
            self.assertEqual(output_check(pvd, [0, 200])["status"], "pass")
            self.assertEqual(output_check(pvd, [0, 10, 200])["status"], "fail")
            (root / "piece.vtu").unlink()
            self.assertEqual(output_check(pvd, [0, 200])["status"], "error")

    def test_field_threshold_and_missing_time_evidence(self):
        spec = load_contract().numerical
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref, candidate = root / "ref.gf", root / "candidate.gf"
            for gf in (ref, candidate):
                gf.write_text("field")
                gf.with_suffix(".mesh").write_text("mesh")
                gf.with_suffix(".meta").write_text("problem=transient_heat\nt_end=200\n")
            result = Score(1, 2, (0, 0, 0), 80, 10, 10, 0, [0, 0, 0], [0.2, 0.1, 0.02], "200")
            with patch("scripts.accept_case.score", return_value=result) as scorer:
                self.assertEqual(field_check(ref, candidate, spec)["status"], "pass")
                result.max = 20
                self.assertEqual(field_check(ref, candidate, spec)["status"], "fail")
                result.rms = float("nan")
                self.assertEqual(field_check(ref, candidate, spec)["status"], "error")
                result.rms, result.span = 1, 0
                self.assertEqual(field_check(ref, candidate, spec)["status"], "error")
                scorer.side_effect = FieldCoverageMismatch("different sampled solid domains")
                self.assertEqual(field_check(ref, candidate, spec)["status"], "fail")
                scorer.side_effect = RuntimeError("probe executable failed")
                self.assertEqual(field_check(ref, candidate, spec)["status"], "error")
                scorer.side_effect = None
                scorer.reset_mock()
                candidate.with_suffix(".meta").write_text("problem=transient_heat\nt_end=100\n")
                self.assertEqual(field_check(ref, candidate, spec)["status"], "error")
                scorer.assert_not_called()
                candidate.with_suffix(".meta").unlink()
                self.assertEqual(field_check(ref, candidate, spec)["status"], "error")


class AcceptanceEntryTest(unittest.TestCase):
    def test_dsl_only_is_incomplete_and_does_not_run_solver(self):
        with tempfile.TemporaryDirectory() as directory, patch("scripts.accept_case.probe_dsl") as solver:
            out = Path(directory) / "evaluation"
            result = evaluate(EXAMPLE, CASE100_CONTRACT, out)
            self.assertEqual(result["overall"], "incomplete")
            self.assertEqual(sum(c["status"] == "not_run" for c in result["checks"]), 3)
            self.assertEqual(json.loads((out / "report.json").read_text()), result)
            self.assertEqual((out / "input.json").read_bytes(), EXAMPLE.read_bytes())
            self.assertEqual((out / "contract.json").read_bytes(), CASE100_CONTRACT.read_bytes())
            solver.assert_not_called()
            with self.assertRaises(FileExistsError):
                evaluate(EXAMPLE, CASE100_CONTRACT, out)

    def test_wrong_dsl_fails_and_is_not_reexecuted(self):
        with tempfile.TemporaryDirectory() as directory, patch("scripts.accept_case.probe_dsl") as solver:
            root = Path(directory)
            raw = json.loads(EXAMPLE.read_text())
            raw["physics"]["material"]["density"] = 7.85
            source = root / "wrong.json"
            source.write_text(json.dumps(raw))
            result = evaluate(source, CASE100_CONTRACT, root / "evaluation", run=True)
            self.assertEqual(result["overall"], "fail")
            self.assertIn("physics.regions.0.density", [c["name"] for c in result["checks"] if c["status"] == "fail"])
            solver.assert_not_called()

    def test_missing_input_is_evaluation_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = evaluate(root / "missing.json", CASE100_CONTRACT, root / "evaluation")
            self.assertEqual(result["overall"], "error")

    def test_complete_mode_calls_all_checks_and_does_not_repair(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("scripts.accept_case.is_built", return_value=True), \
             patch("scripts.accept_case.probe_dsl", return_value=run_report()) as solver, \
             patch("scripts.accept_case.output_check", return_value=check_result("output.series", "output", "pass")) as output, \
             patch("scripts.accept_case.field_check", return_value=check_result("field.final", "numerical", "pass")) as field:
            result = evaluate(EXAMPLE, CASE100_CONTRACT, Path(directory) / "evaluation", run=True)
            self.assertEqual(result["overall"], "pass")
            self.assertEqual(result["mode"], "reexecute_dsl")
            self.assertEqual(result["llm_calls"], 0)
            solver.assert_called_once()
            output.assert_called_once()
            field.assert_called_once()


if __name__ == "__main__":
    unittest.main()
