"""Independent benchmark outcomes, report-only policy, and immutable replay."""
import asyncio
import copy
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import repeat_case as repeat
from scripts.compare_fields import Score


def saved_run(status="halt", rel=.0083):
    return {"status": status, "halt_reason": "accuracy_actions_locked_by_requirement",
            "score": {"rms": .139, "max": .633, "span": 76, "rel_max": rel},
            "accuracy_mode": "adaptive", "accuracy": {"status": "needs_refinement", "relative_indicator": .2325},
            "parse_rounds": 3, "attempts": 0, "asked": [], "seconds": 20,
            "solver_phase": "done", "solver_ok": True, "phys_check_ok": True,
            "tool_calls": None, "assumptions": [], "dsl": None}


class RepeatReportTests(unittest.TestCase):
    def test_reference_pass_is_independent_of_halt_and_zz(self):
        runs = [saved_run() for _ in range(5)]
        with redirect_stdout(io.StringIO()) as output:
            repeat._report(runs, .0834)
        text = output.getvalue()
        self.assertIn("参考误差阈值通过 : 5/5", text)
        self.assertIn("ZZ 空间指标达标 : 0/5", text)
        self.assertIn("流程正常完成   : 0/5", text)
        self.assertNotIn("成功率", text)
        self.assertEqual({r["status"] for r in runs}, {"halt"})

    def test_missing_invalid_and_failed_reference_scores_do_not_pass(self):
        self.assertEqual(repeat._reference_status(saved_run("done", .2), .0834), "FAIL")
        for value in (None, float("nan"), float("inf"), -1, True):
            self.assertEqual(repeat._reference_status(saved_run("done", value), .0834), "N/A")
        row = saved_run("done")
        row.update(score=None, score_error="geometry coverage mismatch")
        self.assertEqual(repeat._reference_status(row, .0834), "ERROR")
        for changes in ({"status": "error"}, {"solver_phase": "compile"},
                        {"solver_ok": False}, {"phys_check_ok": False}, {"accuracy": None}):
            row = {**saved_run(), **changes}
            self.assertNotEqual(repeat._reference_status(row, .0834), "PASS")

    def test_void_labels_and_order_are_ignored_only_when_unreferenced(self):
        a = {"domain": {"voids": [{"name": "hole1", "min": [0, 0, 0], "max": [1, 1, 1]},
                                   {"name": "hole2", "min": [2, 0, 0], "max": [3, 1, 1]}]}}
        original = copy.deepcopy(a)
        b = copy.deepcopy(a)
        for v in b["domain"]["voids"]:
            v["name"] = v["name"].replace("hole", "hole_")
        b["domain"]["voids"].reverse()
        self.assertEqual(repeat._canonical_dsl(a), repeat._canonical_dsl(b))
        self.assertEqual(a, original)
        b["domain"]["voids"][0]["max"][0] = 4
        self.assertNotEqual(repeat._canonical_dsl(a), repeat._canonical_dsl(b))
        a["physics"] = {"boundary": {"hole1": {"temperature": 100}}}
        self.assertEqual(repeat._canonical_dsl(a), a)

    def test_offline_replay_reads_accuracy_and_preserves_source_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = [saved_run() for _ in range(5)]
            for row in rows:
                row.pop("accuracy")
                row.pop("accuracy_mode")
                row.pop("solver_phase")
            summary = directory / "summary.json"
            summary.write_text(json.dumps(rows))
            original = {summary: summary.read_bytes()}
            for i in range(1, 6):
                run = directory / f"run{i:02d}"
                run.mkdir()
                accuracy = run / "accuracy_report.json"
                accuracy.write_text(json.dumps({"policy": {"enabled": True}, "latest_run_phase": "done",
                                                "result": saved_run()["accuracy"]}))
                original[accuracy] = accuracy.read_bytes()
            with redirect_stdout(io.StringIO()), patch.object(repeat, "_one") as model, \
                    patch.object(repeat, "score") as solver:
                out = repeat._replay(directory, .0834)
            model.assert_not_called()
            solver.assert_not_called()
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["counts"], {"runs": 5, "flow_done": 0, "reference_pass": 5, "zz_satisfied": 0})
            self.assertEqual({r["accuracy_mode"] for r in report["runs"]}, {"adaptive"})
            self.assertEqual(len(report["source"]["files_sha256"]), 6)
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)

    def test_report_cli_does_not_need_mfem_or_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "summary.json").write_text(json.dumps([saved_run()]))
            with patch.object(sys, "argv", ["repeat_case.py", "--report-only", tmp, "--tol", ".0834"]), \
                    patch.object(repeat, "_load_env") as env, patch.object(repeat, "mfem_dir") as mfem, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(asyncio.run(repeat.main()), 0)
            env.assert_not_called()
            mfem.assert_not_called()
            with patch.object(sys, "argv", ["repeat_case.py", "--report-only", tmp]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                asyncio.run(repeat.main())  # no guessing historical tolerance

    def test_new_repeat_cli_defaults_to_report_and_records_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "case100"
            case.mkdir()
            (case / "prompt.txt").write_text("一阶，不允许加密")
            (case / "ref.gf").write_text("mock reference")
            score = Score(.1, .2, (0,), 10, 1, 1, 0, [0], [1])
            with patch.object(sys, "argv", ["repeat_case.py", str(case), "-k", "1"]), \
                    patch.object(repeat, "ROOT", root), patch.object(repeat, "_load_env"), \
                    patch.object(repeat, "is_built", return_value=True), \
                    patch.object(repeat, "_one_bounded", return_value=saved_run("done")) as one, \
                    patch.object(repeat, "score", return_value=score), redirect_stdout(io.StringIO()):
                self.assertEqual(asyncio.run(repeat.main()), 0)
            self.assertEqual(one.call_args.kwargs["accuracy_policy"].mode, "report")
            metadata = next((root / "workspace").glob("**/experiment.json"))
            experiment = json.loads(metadata.read_text())
            self.assertEqual(experiment["accuracy_policy"]["mode"], "report")
            self.assertEqual(experiment["reference_files_sha256"],
                             {"ref.gf": hashlib.sha256(b"mock reference").hexdigest()})


if __name__ == "__main__":
    unittest.main()
