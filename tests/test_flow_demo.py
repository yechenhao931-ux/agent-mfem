"""CLI prompt-file input, without remote LLM calls or MFEM execution."""

import asyncio
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from demo import flow_demo


class FlowDemoPromptTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.prompt = self.directory / "热仿真 需求.txt"
        self.text = "二维钢板，左侧 100℃。\n右侧 20℃，其余边界绝热。\n"
        self.prompt.write_text(self.text, encoding="utf-8")

    def assert_cli_error(self, argv, message):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            flow_demo._parse_args(argv)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_reads_multiline_utf8_and_keeps_other_options(self):
        args = flow_demo._parse_args([
            "--prompt", str(self.prompt), "--yes", "--dump-solution", "--max-attempts", "3",
        ])
        self.assertEqual(args.prompt, self.text)
        self.assertEqual(args.input, [])
        self.assertTrue(args.yes)
        self.assertTrue(args.dump_solution)
        self.assertEqual(args.max_attempts, 3)

    def test_utf8_bom(self):
        self.prompt.write_text(self.text, encoding="utf-8-sig")
        self.assertEqual(flow_demo._parse_args(["--prompt", str(self.prompt)]).prompt, self.text)

    def test_snapshot_flag_is_opt_out(self):
        self.assertFalse(flow_demo._parse_args([]).no_state_snapshot)
        self.assertTrue(flow_demo._parse_args(["--no-state-snapshot"]).no_state_snapshot)

    def test_accuracy_defaults_overrides_and_validation(self):
        args = flow_demo._parse_args([])
        self.assertTrue(args.accuracy_policy.enabled)
        self.assertEqual(args.accuracy_policy.relative_target, .02)
        args = flow_demo._parse_args(["--no-accuracy-check", "--accuracy-target", ".01",
                                     "--max-accuracy-attempts", "1"])
        self.assertFalse(args.accuracy_policy.enabled)
        self.assertEqual(args.accuracy_policy.max_attempts, 1)
        self.assertEqual(args.accuracy_policy.relative_target, .01)
        args = flow_demo._parse_args(["--accuracy-lock-order", "--accuracy-lock-mesh"])
        self.assertTrue(args.accuracy_policy.enabled)
        self.assertFalse(args.accuracy_policy.allow_order_increase)
        self.assertFalse(args.accuracy_policy.allow_mesh_refinement)
        self.assertEqual(flow_demo._parse_args([]).accuracy_policy.mode, "adaptive")
        self.assertEqual(flow_demo._parse_args(["--accuracy-mode", "report"]).accuracy_policy.mode, "report")
        self.assertIsNone(flow_demo._parse_args([]).accuracy_policy.strategy)
        for strategy in ("llm", "p_first", "h_first"):
            self.assertEqual(flow_demo._parse_args(["--accuracy-strategy", strategy]).accuracy_policy.strategy, strategy)
        for value in ("nan", "0", "1"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                flow_demo._parse_args(["--accuracy-target", value])

    def test_bad_files(self):
        for path in (self.directory / "missing.txt", self.directory):
            with self.subTest(path=path):
                self.assert_cli_error(["--prompt", str(path)], "无法读取需求文件")
        self.prompt.write_bytes(b"\xff\xfe")
        self.assert_cli_error(["--prompt", str(self.prompt)], "无法读取需求文件")
        for text in ("", " \n\t"):
            self.prompt.write_text(text, encoding="utf-8")
            self.assert_cli_error(["--prompt", str(self.prompt)], "需求文件不能为空")

    def test_conflicting_inputs(self):
        self.assert_cli_error(["--prompt", str(self.prompt), "另一条需求"], "不能与位置参数")
        self.assert_cli_error(["--prompt", str(self.prompt), "--sanity-only"], "仅支持 DSL JSON")

    def test_missing_prompt_argument(self):
        self.assert_cli_error(["--prompt"], "expected one argument")

    def test_existing_input_modes(self):
        for argv, expected in (([], ("demo", None)), (["二维钢板"], ("intent", "二维钢板"))):
            args = flow_demo._parse_args(argv)
            self.assertIsNone(args.prompt)
            self.assertEqual(flow_demo._resolve_input(args.input), expected)
        dsl = self.directory / "input.json"
        dsl.write_text("{}", encoding="utf-8")
        args = flow_demo._parse_args([str(dsl)])
        self.assertEqual(flow_demo._resolve_input(args.input), ("dsl", dsl))

    def test_main_passes_file_contents_to_intent_flow(self):
        run = AsyncMock(return_value={"status": "halt", "trace": [], "halt_reason": "test"})
        logger = MagicMock()
        logger.__enter__.return_value.log_path = flow_demo.ROOT / "logs" / "test.log"
        with (
            patch("sys.argv", ["flow_demo.py", "--prompt", str(self.prompt), "--yes"]),
            patch.object(flow_demo, "_load_env"),
            patch.object(flow_demo, "_setup_logging"),
            patch.object(flow_demo, "_detect_llm", return_value=None),
            patch.object(flow_demo, "_detect_mfem", return_value=None),
            patch.object(flow_demo, "RunLogger", return_value=logger),
            patch.object(flow_demo, "LLMClient"),
            patch.object(flow_demo, "run_from_intent", run),
            patch.object(flow_demo, "run_repair_loop", new_callable=AsyncMock) as dsl_run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asyncio.run(flow_demo.main())
        run.assert_awaited_once()
        self.assertEqual(run.call_args.args[0], self.text)
        self.assertIs(run.call_args.kwargs["ask_confirm"], flow_demo._auto_confirm)
        dsl_run.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
