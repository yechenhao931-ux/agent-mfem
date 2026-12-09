import json
import unittest

from agent_mfem.agent.intent_parser import _FillSession, parse_intent
from agent_mfem.llm import ToolCall, assistant


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def bind_tools(self, tools):
        self.tools = {tool.name: tool for tool in tools}
        return self

    async def invoke(self, messages):
        self.requests.append(messages)
        return assistant(tool_calls=[
            ToolCall(str(index), name, args)
            for index, (name, args) in enumerate(next(self.replies))
        ])


class FieldExpressionIntentTests(unittest.IsolatedAsyncioTestCase):
    async def test_parse_and_snapshot_keep_initial_and_source_expressions(self):
        initial = {"type": "expression", "expression": "20+10*sin(pi*x/0.1)"}
        source = {"type": "expression", "expression": "2000*sin(pi*x/0.1)*exp(-t/10)"}
        llm = ScriptedLLM([
            [("set_fields", {"dim": 2, "size": [0.1, 0.1], "conductivity": 50,
                             "density": 7800, "specific_heat": 500}),
             ("set_expression_source", {"expression": source["expression"]})],
            [("set_transient", {"t_end": 10, "dt": 0.1, "initial_temperature": initial}),
             ("set_fields", {"resolution": [10, 10]})],
            [("finalize", {})],
        ])

        result = await parse_intent(llm, "二维空间初温与时空热源", max_rounds=3)

        self.assertIn("set_expression_source", llm.tools)
        snapshot = json.loads(llm.requests[1][-1].content.split("\n", 1)[1])
        self.assertEqual(snapshot["current_partial_dsl"]["problem"]["type"], "transient_heat")
        self.assertEqual(snapshot["current_partial_dsl"]["physics"]["source"], source)
        snapshot = json.loads(llm.requests[2][-1].content.split("\n", 1)[1])
        self.assertEqual(snapshot["current_partial_dsl"]["physics"]["source"], source)
        self.assertEqual(snapshot["current_partial_dsl"]["physics"]["initial_temperature"], initial)
        physics = result.dsl.normalized()["physics"]
        self.assertEqual(physics["source"], source)
        self.assertEqual(physics["initial_temperature"], initial)

    def test_initial_temperature_cannot_use_time(self):
        session = _FillSession(lambda _: "")
        response = session.set_transient({
            "t_end": 2, "dt": 0.1,
            "initial_temperature": {"type": "expression", "expression": "20+t"},
        })

        self.assertIn("不能包含 t", response)
        self.assertEqual(session.state, {"problem": {"type": "steady_heat"}})

    def test_formula_does_not_drop_explicit_gmsh_or_change_to_constant(self):
        session = _FillSession(lambda _: "")
        session.set_fields({"dim": 2, "size": [0.1, 0.1], "conductivity": 50})
        session.set_boundary({"face": "left", "type": "dirichlet", "temperature": 20})
        session.use_gmsh_mesh({})
        session.set_expression_source({"expression": "100*x"})

        response, result = session.finalize()

        self.assertIsNone(result)
        self.assertIn("gmsh", response.lower())
        self.assertEqual(session.state["domain"]["mesh"]["backend"], "gmsh")
        self.assertEqual(session.state["physics"]["source"]["expression"], "100*x")
