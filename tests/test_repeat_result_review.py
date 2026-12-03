"""Exercise the real repeat CLI/flow/MFEM with isolated, labelled model doubles."""
import asyncio
from contextlib import redirect_stdout, redirect_stderr
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow import pipeline
from agent_mfem.llm.messages import assistant, ToolCall
from agent_mfem.observability import RunLogger
from agent_mfem.result_review import ReviewPolicy
from agent_mfem.runner import is_built, mfem_dir
from scripts import repeat_case as repeat
from scripts.run_case112_result_review import CASE, initial_dsl, prepare_reference


class ReviewClientDouble:
    instances = []

    def __init__(self, *, logger=None, temperature=None):
        self.logger, self.temperature = logger, temperature
        self.payloads = []
        self.instances.append(self)

    def bind_tools(self, tools):
        return self

    async def invoke(self, messages):
        payload = json.loads(messages[-1].content)
        self.payloads.append(payload)
        good = payload["evidence"]["algebraic_acceptance"]
        args = {"action": "accept" if good else "repair_solver", "reason": "test double",
                "evidence_ids": ["E_residual"], "expected_effect": "reduce algebraic error"}
        if not good:
            args["solver"] = {"tol": 1e-11, "preconditioner": "jacobi", "max_iter": 1000}
        message = assistant(tool_calls=[ToolCall("review", "submit_result_review", args)])
        if self.logger:
            self.logger.log_llm_request([m.to_openai() for m in messages])
            self.logger.log_llm_response(message.to_openai(), "tool_calls",
                                         usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        return message


class ReviewWiringTests(unittest.TestCase):
    def test_usage_keeps_unknown_calls_and_adds_subtotals(self):
        with tempfile.TemporaryDirectory() as tmp:
            with RunLogger(path=Path(tmp)/"base") as a, RunLogger(path=Path(tmp)/"review") as b:
                a.log_llm_request([])
                combined = repeat._combined_usage(a, b)
                self.assertIsNone(combined["total_tokens"])
                self.assertFalse(combined["usage_complete"])
                b.log_llm_request([])
                b.log_llm_response({}, "stop", {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15})
                combined = repeat._combined_usage(a, b)
                self.assertEqual(combined["total_tokens"], 15)
                self.assertEqual(combined["usage_missing_calls"], 1)
                self.assertFalse(combined["usage_complete"])

    def test_cli_rejects_invalid_contract_before_model_calls(self):
        for extra in (["--review-residual-tol", "nan"], ["--review-max-repairs", "-1"],
                      ["--review-residual-tol", "inf"], ["--review-max-repairs", "6"]):
            with patch("sys.argv", ["repeat_case.py", "case/case112", "--llm-result-review", *extra]), \
                    patch.object(repeat, "_load_env") as env, redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                asyncio.run(repeat.main())
            env.assert_not_called()

    def test_main_flow_leaves_review_disabled_by_default(self):
        # Reach the existing RUN node; do not call the reviewer without the opt-in.
        graph = pipeline.build_flow(enable_sanity=False)
        fake_report = SimpleNamespace(phase="done")
        state = {"report": fake_report}
        self.assertEqual(graph._next("run", state), "phys_check")
        state["result_review_policy"] = ReviewPolicy()
        self.assertEqual(graph._next("run", state), "result_review")

    def test_transient_mesh_review_stops_explicitly_before_solve(self):
        raw = initial_dsl().normalized()
        raw["problem"]["type"] = "transient_heat"
        raw["numerics"]["time"] = {"t_end": 1, "dt": .1}
        raw["physics"]["initial_temperature"] = 0
        raw["physics"]["material"].update(density=7800, specific_heat=500)
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline.runner, "probe_dsl") as run:
            state = asyncio.run(pipeline.run_repair_loop(
                HeatDSL.from_dict(raw), None, Path(tmp), enable_sanity=False,
                result_review_policy=ReviewPolicy(allow_mesh_changes=True)))
        run.assert_not_called()
        self.assertEqual(state["halt_reason"], "result_review_unsupported_transient")
        self.assertEqual(state["result_review_status"], "unsupported")

    def test_transient_mesh_review_skips_when_policy_allows(self):
        raw = initial_dsl().normalized()
        raw["problem"]["type"] = "transient_heat"
        raw["numerics"]["time"] = {"t_end": 1, "dt": .1}
        raw["physics"]["initial_temperature"] = 0
        raw["physics"]["material"].update(density=7800, specific_heat=500)
        fake_report = pipeline.runner.RunReport(
            True, "done", False, "", 0, False, "", "",
            {"converged": True, "T_min": 0.0, "T_max": 100.0, "T_mean": 50.0,
             "nonfinite_nodes": 0, "ndofs": 100, "num_elements": 64, "steps": 10},
        )
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(pipeline.runner, "probe_dsl", return_value=fake_report) as run, \
                patch.object(pipeline.review_mod, "run_result_review") as review:
            state = asyncio.run(pipeline.run_repair_loop(
                HeatDSL.from_dict(raw), None, Path(tmp), enable_sanity=False,
                accuracy_policy=AccuracyPolicy(enabled=False),
                result_review_policy=ReviewPolicy(allow_mesh_changes=True, skip_unsupported=True)))
        run.assert_called_once()
        review.assert_not_called()
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["result_review_status"], "skipped_transient")
        self.assertIsNone(state.get("result_review_stop_reason"))

    def test_failed_review_request_keeps_earlier_token_usage(self):
        async def fail_review(intent, llm, workdir, **kwargs):
            llm.logger.log_llm_request([])
            llm.logger.log_llm_response({}, "stop", {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15})
            kwargs["result_review_llm"].logger.log_llm_request([])
            raise RuntimeError("review transport failed")
        with tempfile.TemporaryDirectory() as tmp, patch.object(repeat, "LLMClient", ReviewClientDouble), \
                patch.object(repeat, "run_from_intent", side_effect=fail_review):
            row = asyncio.run(repeat._one("test", Path(tmp), 1.0, 120,
                                          result_review_policy=ReviewPolicy()))
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["result_review_calls"], 1)
        self.assertIsNone(row["result_review_usage"]["total_tokens"])
        self.assertEqual(row["total_tokens"], 15)
        self.assertEqual(row["usage_missing_calls"], 1)
        self.assertFalse(row["usage_complete"])


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class RepeatReviewIntegrationTests(unittest.TestCase):
    def test_two_repeat_runs_parse_solve_review_repair_and_score_final_field(self):
        async def parse_double(*args, **kwargs):
            return SimpleNamespace(dsl=initial_dsl(), rounds=1, assumptions=[])

        ReviewClientDouble.instances = []
        def local_model_double_worker(intent, workdir, temperature, timeout, *, run_timeout, **options):
            # Model doubles stay in this test process. Real worker isolation is
            # exercised separately by test_repeat_deadline, without API calls.
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(repeat._one(
                    intent, workdir, temperature, timeout, **options))).result()
        with tempfile.TemporaryDirectory(prefix="test_repeat_review_") as tmp:
            root = Path(tmp)
            case = root/"case112"
            prepare_reference(case)
            (case/"prompt.txt").write_text((CASE/"prompt.txt").read_text())
            argv = ["repeat_case.py", str(case), "-k", "2", "--tol", ".0834", "--temperature", "1.0",
                    "--llm-result-review", "--probe", "5"]
            with patch("sys.argv", argv), patch.object(repeat, "ROOT", root), \
                    patch.object(repeat, "_load_env"), patch.object(repeat, "LLMClient", ReviewClientDouble), \
                    patch.object(repeat, '_one_bounded', side_effect=local_model_double_worker), \
                    patch.object(pipeline, "parse_intent", side_effect=parse_double) as parse, \
                    redirect_stdout(io.StringIO()) as output:
                self.assertEqual(asyncio.run(repeat.main()), 0)
            self.assertEqual(parse.call_count, 2)
            experiment = next((root/"workspace").glob("**/experiment.json"))
            metadata = json.loads(experiment.read_text())
            self.assertEqual(metadata["result_review_policy"]["relative_residual"], 1e-8)
            summary = json.loads((experiment.parent/"summary.json").read_text())
            self.assertEqual(len(summary), 2)
            for i, row in enumerate(summary, 1):
                self.assertEqual(row["status"], "done")
                self.assertEqual(row["reference_status"], "PASS")
                self.assertEqual(row["result_review_status"], "accepted")
                self.assertEqual(row["result_review_calls"], 2)
                self.assertEqual(row["result_review_repairs"], 1)
                self.assertEqual(row["total_tokens"], 240)  # synthetic usage, two review calls
                self.assertEqual(row["result_review_usage"]["total_tokens"], 240)
                self.assertEqual(row["accuracy"]["status"], "satisfied")
                self.assertLess(row["solver_diag"]["true_residual_l2"]/row["solver_diag"]["rhs_l2"], 1e-8)
                run = experiment.parent/f"run{i:02d}"
                history = json.loads((run/"result_review_report.json").read_text())["history"]
                self.assertEqual(len(history[0]["rounds"]), 2)
                first = run/"result_review/cycle_00/solve_00"
                final = run/"result_review/cycle_00/solve_01"
                self.assertNotEqual((first/"case112.gf").read_bytes(), (final/"case112.gf").read_bytes())
                self.assertEqual((run/"case112.gf").read_bytes(), (final/"case112.gf").read_bytes())
                self.assertEqual((first/"case112.mesh").read_bytes(), (final/"case112.mesh").read_bytes())
                self.assertTrue((run/"case112/case112.pvd").exists())
            self.assertEqual(len(ReviewClientDouble.instances), 4)
            self.assertTrue(all(client.temperature == 1.0 for client in ReviewClientDouble.instances))
            for client in ReviewClientDouble.instances:
                for payload in client.payloads:
                    self.assertNotIn("oracle", payload)
                    self.assertNotIn("reference", payload)
            self.assertIn("代数结果审阅通过 : 2/2", output.getvalue())

    def test_transient_case116_review_repairs_loose_tol_and_passes_reference(self):
        dsl_raw = json.loads((repeat.ROOT / "examples/transient_heat_slab_quench_2d.json").read_text())
        dsl_raw["numerics"]["solver"]["tol"] = 1e-2
        loose_dsl = HeatDSL.from_dict(dsl_raw)

        async def parse_double(*args, **kwargs):
            return SimpleNamespace(dsl=loose_dsl.model_copy(deep=True), rounds=1, assumptions=[])

        ReviewClientDouble.instances = []
        def local_model_double_worker(intent, workdir, temperature, timeout, *, run_timeout, **options):
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(repeat._one(
                    intent, workdir, temperature, timeout, **options))).result()

        with tempfile.TemporaryDirectory(prefix="test_transient_review_case116_") as tmp:
            root = Path(tmp)
            case_src = repeat.ROOT / "case/case116"
            case = root / "case116"
            case.mkdir()
            for fname in ("prompt.txt", "ref.gf", "ref.mesh", "ref.meta"):
                (case / fname).write_bytes((case_src / fname).read_bytes())
            argv = ["repeat_case.py", str(case), "-k", "1", "--tol", "0.02",
                    "--llm-result-review", "--probe", "9"]
            with patch("sys.argv", argv), patch.object(repeat, "ROOT", root), \
                    patch.object(repeat, "_load_env"), patch.object(repeat, "LLMClient", ReviewClientDouble), \
                    patch.object(repeat, "_one_bounded", side_effect=local_model_double_worker), \
                    patch.object(pipeline, "parse_intent", side_effect=parse_double):
                self.assertEqual(asyncio.run(repeat.main()), 0)
            experiment = next((root / "workspace").glob("**/experiment.json"))
            summary = json.loads((experiment.parent / "summary.json").read_text())
            self.assertEqual(len(summary), 1)
            row = summary[0]
            self.assertEqual(row["status"], "done")
            self.assertEqual(row["reference_status"], "PASS")
            self.assertEqual(row["result_review_status"], "accepted")
            self.assertEqual(row["result_review_repairs"], 1)
            self.assertEqual(row["result_review_calls"], 2)
            self.assertEqual(row["solver_diag"]["residual_scope"], "worst_step")
            self.assertLess(row["solver_diag"]["true_residual_l2"] / row["solver_diag"]["rhs_l2"], 1e-8)
            first_payload = ReviewClientDouble.instances[-1].payloads[0]
            self.assertEqual(first_payload["evidence"]["E_residual"]["scope"], "worst_step")
            self.assertFalse(first_payload["evidence"]["E_residual"]["passed"])
            self.assertGreater(first_payload["evidence"]["E_residual"]["worst_step"], 0)


if __name__ == "__main__":
    unittest.main()
