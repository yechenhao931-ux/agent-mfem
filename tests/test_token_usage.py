"""Account for provider usage, including tool rounds and final SSE usage chunks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger


def _completion(usage, *, tool_call=False):
    message = {"role": "assistant", "content": "完成"}
    if tool_call:
        message.update(content=None, tool_calls=[{
            "id": "call-1", "type": "function",
            "function": {"name": "set_fields", "arguments": '{"dim":2}'},
        }])
    return {
        "id": "chat-test", "object": "chat.completion", "created": 0,
        "model": "test", "usage": usage,
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "tool_calls" if tool_call else "stop"}],
    }


def _chunk(content=None, *, finish=None, usage=None, usage_only=False):
    return {
        "id": "chat-test", "object": "chat.completion.chunk", "created": 0,
        "model": "test", "usage": usage,
        "choices": [] if usage_only else [{
            "index": 0, "delta": {"content": content}, "finish_reason": finish,
        }],
    }


class RunLoggerUsageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logger = RunLogger(Path(temp.name) / "run")
        self.addCleanup(self.logger.close)

    def test_reported_total_is_authoritative_and_tools_are_not_added(self):
        log = self.logger
        log.log_llm_request([{"role": "user", "content": "长提示词" * 100}])
        self.assertIsNone(log.summary()["total_tokens"])
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 115,
                 "completion_tokens_details": {"reasoning_tokens": 5}}
        log.log_llm_response({"role": "assistant", "content": "答案"}, "stop", usage)
        log.log_tool_call("read", {})
        log.log_tool_result("read", ok=True, value="长工具结果" * 200)
        log.log_tool_result("read", ok=False, error="失败" * 200)
        self.assertEqual(log.tokens.total, 115)
        log.log_llm_request([{"role": "tool", "content": "长工具结果" * 200}])
        log.log_llm_response({}, "stop", {
            "prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220,
        })
        self.assertEqual(log.tokens.total, 335)
        self.assertEqual(log.summary()["prompt_tokens"], 300)
        self.assertEqual(log.summary()["completion_tokens"], 30)
        self.assertEqual(log.summary()["usage_reported_calls"], 2)
        self.assertTrue(log.summary()["usage_complete"])
        log.close()
        log.close()  # Closing twice must not duplicate the final summary.
        rows = [json.loads(line) for line in log.jsonl_path.read_text().splitlines()]
        responses = [row for row in rows if row["event"] == "llm_response"]
        self.assertEqual(responses[0]["usage"], usage)
        self.assertTrue(all("est_tokens" not in row for row in rows))
        self.assertEqual(sum(row["event"] == "summary" for row in rows), 1)
        self.assertEqual(rows[-1]["total_tokens"], 335)
        self.assertNotIn("tool_tokens", rows[-1])
        self.assertIn("total=115 tok (API)", log.log_path.read_text())

    def test_missing_usage_keeps_known_subtotal_and_marks_coverage(self):
        log = self.logger
        log.log_llm_request([])
        log.log_llm_response({}, usage={
            "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
        })
        log.log_llm_request([])
        log.log_llm_response({"content": "No usage returned"})
        log.log_llm_request([])  # A failed request with no response also counts as missing.
        summary = log.usage_summary()
        self.assertEqual(summary["total_tokens"], 15)
        self.assertEqual(summary["usage_reported_calls"], 1)
        self.assertEqual(summary["usage_missing_calls"], 2)
        self.assertFalse(summary["usage_complete"])

    def test_absent_or_invalid_usage_is_not_estimated_or_inferred(self):
        log = self.logger
        for usage in (None, {}, {"total_tokens": None}, {"total_tokens": -1},
                      {"total_tokens": True}, {"total_tokens": "15"},
                      {"prompt_tokens": 10, "completion_tokens": 5}):
            log.log_llm_request([])
            log.log_llm_response({}, usage=usage)
        summary = log.usage_summary()
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.assertIsNone(summary[key])
        self.assertEqual(summary["token_source"], "unavailable")
        self.assertEqual(summary["usage_missing_calls"], 7)
        self.assertEqual(summary["usage_reported_calls"], 0)

    def test_total_only_usage_preserves_unknown_breakdown(self):
        log = self.logger
        for usage in ({"total_tokens": 127},
                      {"total_tokens": 12, "prompt_tokens": 10, "completion_tokens": 2}):
            log.log_llm_request([])
            log.log_llm_response({}, usage=usage)
        summary = log.usage_summary()
        self.assertEqual(summary["total_tokens"], 139)
        self.assertIsNone(summary["prompt_tokens"])
        self.assertIsNone(summary["completion_tokens"])
        self.assertTrue(summary["usage_complete"])

    def test_zero_usage_and_no_calls_are_distinct_from_missing_usage(self):
        log = self.logger
        self.assertEqual(log.summary()["total_tokens"], 0)
        self.assertTrue(log.summary()["usage_complete"])
        log.log_llm_request([])
        log.log_llm_response({}, usage={
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        })
        self.assertEqual(log.summary()["total_tokens"], 0)
        self.assertEqual(log.summary()["usage_reported_calls"], 1)
        self.assertTrue(log.summary()["usage_complete"])


class ClientUsageTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logger = RunLogger(Path(temp.name) / "llm")
        self.addCleanup(self.logger.close)

    def _client(self, handler):
        sdk = AsyncOpenAI(
            api_key="test", base_url="https://example.test/v1", max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        self.addAsyncCleanup(sdk.close)
        with patch("agent_mfem.llm.client._load_dotenv"):
            client = LLMClient(model="test", api_key="test", logger=self.logger)
        client._client = sdk
        return client

    async def test_provider_options_and_omitted_temperature_survive_binding(self):
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=_completion({"total_tokens": 1}))

        client = self._client(handler)
        client.temperature = None
        client.extra_body = {"thinking": {"type": "disabled"}}
        await client.bind_tools([]).invoke("test")
        self.assertNotIn("temperature", bodies[0])
        self.assertEqual(bodies[0]["thinking"], {"type": "disabled"})

    async def test_http_usage_survives_tool_binding_and_multiple_rounds(self):
        bodies = []
        usages = [{"prompt_tokens": 186, "completion_tokens": 21, "total_tokens": 207},
                  {"prompt_tokens": 300, "completion_tokens": 29, "total_tokens": 329}]

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=_completion(
                usages[len(bodies) - 1], tool_call=len(bodies) == 1))

        client = self._client(handler).bind_tools([SimpleNamespace(
            name="set_fields", description="Set DSL fields", input_schema={"type": "object"},
        )])
        first = await client.invoke("构建二维导热问题")
        self.assertEqual(first.tool_calls[0].arguments, {"dim": 2})
        self.logger.log_tool_result("set_fields", ok=True, value={"dim": 2})
        await client.chat([
            {"role": "user", "content": "构建二维导热问题"}, first,
            {"role": "tool", "tool_call_id": "call-1", "content": '{"dim":2}'},
        ])
        self.assertIn("tools", bodies[0])
        self.assertEqual(bodies[1]["messages"][-1]["role"], "tool")
        self.assertEqual(self.logger.summary()["total_tokens"], 536)
        self.assertEqual(self.logger.summary()["prompt_tokens"], 486)
        self.assertEqual(self.logger.summary()["completion_tokens"], 50)
        self.assertTrue(self.logger.summary()["usage_complete"])

    async def test_missing_http_usage_does_not_break_answer(self):
        client = self._client(lambda _: httpx.Response(200, json=_completion(None)))
        result = await client.invoke("test")
        self.assertEqual(result.content, "完成")
        self.assertIsNone(self.logger.summary()["total_tokens"])
        self.assertFalse(self.logger.summary()["usage_complete"])

    async def test_failed_http_request_is_not_counted_as_zero_usage(self):
        def handler(request):
            raise httpx.ReadTimeout("mock timeout", request=request)

        client = self._client(handler)
        from openai import APITimeoutError
        with self.assertRaises(APITimeoutError):
            await client.invoke("test")
        self.assertEqual(self.logger.summary()["usage_missing_calls"], 1)
        self.assertIsNone(self.logger.summary()["total_tokens"])

    async def test_stream_reads_final_empty_choices_usage_before_done(self):
        usage = {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34}
        chunks = [_chunk("你好"), _chunk("世界"), _chunk(finish="stop"),
                  _chunk(usage=usage, usage_only=True)]

        def handler(request):
            body = json.loads(request.content)
            self.assertTrue(body["stream_options"]["include_usage"])
            data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=data + "data: [DONE]\n\n")

        client = self._client(handler)
        events = []
        async for event in client.stream("test"):
            events.append(event)
            if event.done:
                self.assertEqual(self.logger.tokens.total, 34)
                break  # Common consumer behavior: usage must already be recorded.
        self.assertEqual("".join(e.delta for e in events), "你好世界")
        self.assertEqual(events[-1].accumulated, "你好世界")
        self.assertEqual(sum(e.done for e in events), 1)
        self.assertEqual(self.logger.summary()["usage_reported_calls"], 1)
        self.assertTrue(self.logger.summary()["usage_complete"])

    async def test_stream_without_usage_is_explicitly_incomplete(self):
        data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in
                       [_chunk("answer"), _chunk(finish="stop")]) + "data: [DONE]\n\n"
        client = self._client(lambda _: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=data))
        events = [event async for event in client.stream("test")]
        self.assertTrue(events[-1].done)
        self.assertIsNone(self.logger.summary()["total_tokens"])
        self.assertEqual(self.logger.summary()["usage_missing_calls"], 1)


class BenchmarkUsageTest(unittest.IsolatedAsyncioTestCase):
    async def test_repeat_case_keeps_usage_on_success_and_later_failure(self):
        from scripts.repeat_case import _one

        for failed in (False, True):
            async def run(intent, llm, workdir, **kwargs):
                llm.logger.log_llm_request([])
                llm.logger.log_llm_response({}, usage={
                    "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                })
                if failed:
                    llm.logger.log_llm_request([])
                    raise RuntimeError("later API call failed")
                return {"trace": [], "status": "done"}

            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as temp, \
                 patch("scripts.repeat_case.run_from_intent", side_effect=run), \
                 patch("agent_mfem.llm.client._load_dotenv"):
                row = await _one("test", Path(temp), 1.0, 30)
                self.assertEqual(row["total_tokens"], 120)
                self.assertEqual(row["token_source"], "api_usage")
                self.assertEqual(row["usage_complete"], not failed)
                self.assertEqual(row["usage_missing_calls"], int(failed))
                self.assertEqual(row["status"], "error" if failed else "done")


if __name__ == "__main__":
    unittest.main()
