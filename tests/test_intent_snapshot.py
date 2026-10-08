import copy
import json
import unittest
from unittest.mock import patch

from agent_mfem.agent.intent_parser import _FillSession, parse_intent
from agent_mfem.llm import ToolCall, assistant, to_openai


MARKER = "[CURRENT_DSL_SNAPSHOT]\n"


def payload(text):
    return json.loads(text.removeprefix(MARKER))


def calls(*entries):
    return assistant(tool_calls=[ToolCall(str(i), name, args)
                                 for i, (name, args) in enumerate(entries)])


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def bind_tools(self, tools):
        return self

    async def invoke(self, messages):
        # Match the transport shape, and freeze it before subsequent mutations.
        self.requests.append(copy.deepcopy(to_openai(messages)))
        return next(self.replies)


class SnapshotTests(unittest.TestCase):
    def test_initial_snapshot_is_read_only_and_does_not_fill_defaults(self):
        session = _FillSession(lambda _: "")
        before = copy.deepcopy(session.state)
        with patch.object(session, "finalize", side_effect=AssertionError):
            snapshot = payload(session.snapshot())
        self.assertEqual(session.state, before)
        self.assertEqual(snapshot["current_partial_dsl"], {"problem": {"type": "steady_heat"}})
        self.assertEqual(len(snapshot["missing_required"]), 4)
        self.assertEqual(snapshot["assumptions"], [])

    def test_snapshot_preserves_saved_values_and_is_frozen(self):
        session = _FillSession(lambda _: "")
        session.set_fields({"dim": 2, "size": [.1, .1], "conductivity": 50})
        session.set_boundary({"face": "left", "type": "dirichlet", "temperature": 0})
        session.assumptions.append("测试假设")
        before = copy.deepcopy(session.state)
        snapshot = payload(session.snapshot())
        self.assertEqual(snapshot["current_partial_dsl"], before)
        self.assertEqual(snapshot["missing_required"], [])
        self.assertEqual(snapshot["assumptions"], ["测试假设"])
        self.assertNotIn("numerics", snapshot["current_partial_dsl"])
        self.assertNotIn("mesh", snapshot["current_partial_dsl"]["domain"])
        session.set_fields({"conductivity": 60})
        self.assertEqual(snapshot["current_partial_dsl"]["physics"]["material"]["conductivity"], 50)

    def test_transient_snapshot_reflects_tool_side_effects(self):
        session = _FillSession(lambda _: "")
        session.set_transient({"t_end": 10, "dt": 1, "initial_temperature": 20})
        snapshot = payload(session.snapshot())
        self.assertEqual(snapshot["current_partial_dsl"], session.state)
        self.assertEqual(snapshot["current_partial_dsl"]["problem"]["type"], "transient_heat")
        self.assertTrue(any("材料密度" in item for item in snapshot["missing_required"]))


class SnapshotRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_snapshot_can_be_disabled_without_changing_result(self):
        result_values = []
        for enabled in (True, False):
            llm = ScriptedLLM([
                calls(("set_fields", {"dim": 2, "size": [.1, .1], "conductivity": 50}),
                      ("set_boundary", {"face": "left", "type": "dirichlet", "temperature": 100})),
                calls(("finalize", {})),
            ])
            result = await parse_intent(llm, "测试需求", include_state_snapshot=enabled)
            result_values.append(result.dsl.normalized())
            for request in llm.requests:
                self.assertEqual(any((m.get("content") or "").startswith(MARKER) for m in request), enabled)
                self.assertEqual("[CURRENT_DSL_SNAPSHOT]" in request[0]["content"], enabled)
        self.assertEqual(*result_values)

    async def test_each_request_has_one_current_snapshot_and_intact_tool_history(self):
        llm = ScriptedLLM([
            calls(("set_fields", {"dim": 2, "size": [.1, .1], "conductivity": 50}),
                  ("set_boundary", {"face": "left", "type": "dirichlet", "temperature": 100})),
            calls(("set_fields", {"conductivity": 60})),
            calls(("finalize", {})),
        ])
        result = await parse_intent(llm, "测试需求", max_rounds=3)
        self.assertEqual(result.dsl.physics.material.conductivity, 60)
        snapshots = []
        for request in llm.requests:
            self.assertEqual(request[1], {"role": "user", "content": "测试需求"})
            present = [m for m in request if (m.get("content") or "").startswith(MARKER)]
            self.assertEqual(len(present), 1)
            self.assertIs(present[0], request[-1])
            snapshots.append(payload(present[0]["content"]))
            # Snapshot must not interrupt an assistant's tool-response group.
            pending = set()
            for message in request:
                if message["role"] == "assistant":
                    self.assertFalse(pending)
                    pending = {tc["id"] for tc in message.get("tool_calls", [])}
                elif message["role"] == "tool":
                    self.assertIn(message["tool_call_id"], pending)
                    pending.remove(message["tool_call_id"])
                else:
                    self.assertFalse(pending)
            self.assertFalse(pending)
        self.assertNotIn("domain", snapshots[0]["current_partial_dsl"])
        self.assertEqual(snapshots[1]["current_partial_dsl"]["physics"]["material"]["conductivity"], 50)
        self.assertEqual(snapshots[2]["current_partial_dsl"]["physics"]["material"]["conductivity"], 60)
        self.assertNotIn("numerics", snapshots[2]["current_partial_dsl"])

    async def test_rejected_calls_and_text_retry_do_not_pollute_snapshot(self):
        llm = ScriptedLLM([
            calls(("set_fields", {"dim": 4})),
            assistant("不用工具的回答"),
            calls(("set_fields", {"dim": 2, "size": [.1, .1], "conductivity": 50}),
                  ("set_boundary", {"face": "left", "type": "dirichlet", "temperature": 100}),
                  ("finalize", {})),
        ])
        result = await parse_intent(llm, "测试需求", max_rounds=3)
        self.assertEqual(result.rounds, 3)
        for request in llm.requests:
            self.assertEqual(sum((m.get("content") or "").startswith(MARKER) for m in request), 1)
            self.assertNotIn("domain", payload(request[-1]["content"])["current_partial_dsl"])
        self.assertTrue(any("校验失败" in (m.get("content") or "") for m in llm.requests[-1]))

    async def test_user_clarification_stays_in_history_without_inventing_state(self):
        llm = ScriptedLLM([
            calls(("ask_user", {"questions": ["导热系数是多少？"]})),
            calls(("set_fields", {"dim": 2, "size": [.1, .1], "conductivity": 50}),
                  ("set_boundary", {"face": "left", "type": "dirichlet", "temperature": 100}),
                  ("finalize", {})),
        ])
        await parse_intent(llm, "测试需求", ask_user=lambda _: "导热系数为50", max_rounds=2)
        request = llm.requests[1]
        self.assertTrue(any("导热系数为50" in (m.get("content") or "") for m in request))
        self.assertNotIn("physics", payload(request[-1]["content"])["current_partial_dsl"])
