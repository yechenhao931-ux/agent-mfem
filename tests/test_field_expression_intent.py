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

    async def test_parse_and_snapshot_keep_conductivity_and_dirichlet_expressions(self):
        conductivity = {"type": "expression", "expression": "1+0.3*cos(2*pi*x)"}
        temperature = {"type": "expression", "expression": "20+5*y+2*t"}
        llm = ScriptedLLM([
            [("set_fields", {"dim": 2, "size": [1.0, 1.0], "conductivity": conductivity,
                             "density": 7800, "specific_heat": 500}),
             ("set_boundary", {"face": "left", "type": "dirichlet", "temperature": temperature})],
            [("set_transient", {"t_end": 0.1, "dt": 0.01, "initial_temperature": 20})],
            [("finalize", {})],
        ])

        result = await parse_intent(llm, "二维板的导热系数随 x 变化，左边定温随 y 和时间变化", max_rounds=3)

        for request in llm.requests[1:]:
            partial = json.loads(request[-1].content.split("\n", 1)[1])["current_partial_dsl"]["physics"]
            self.assertEqual(partial["material"]["conductivity"], conductivity)
            self.assertEqual(partial["boundary"]["left"]["temperature"], temperature)
        physics = result.dsl.normalized()["physics"]
        self.assertEqual(physics["material"]["conductivity"], conductivity)
        self.assertEqual(physics["boundary"]["left"]["temperature"], temperature)

    async def test_piecewise_source_and_boundary_are_kept_as_structured_fields(self):
        source = {
            "type": "piecewise",
            "branches": [{"t_start": 0, "t_end": 0.2,
                          "value": {"type": "expression", "expression": "10*sqrt(1+x)*abs(y)"}}],
            "default": 0,
        }
        temperature = {
            "type": "piecewise",
            "branches": [{"t_start": 0, "t_end": 0.2, "value": 20}],
            "default": {"type": "expression", "expression": "20+log(1+y)"},
        }
        llm = ScriptedLLM([
            [("set_fields", {"dim": 2, "size": [1.0, 1.0], "conductivity": 50,
                             "density": 7800, "specific_heat": 500}),
             ("set_piecewise_source", {key: source[key] for key in ("branches", "default")}),
             ("set_boundary", {"face": "left", "type": "dirichlet", "temperature": temperature})],
            [("set_transient", {"t_end": 0.5, "dt": 0.1, "initial_temperature": 20})],
            [("finalize", {})],
        ])

        result = await parse_intent(llm, "给二维板分段体热源和左边分段定温", max_rounds=3)

        self.assertIn("set_piecewise_source", llm.tools)
        state = json.loads(llm.requests[1][-1].content.split("\n", 1)[1])["current_partial_dsl"]
        self.assertEqual(state["problem"]["type"], "transient_heat")
        for physics in (state["physics"], result.dsl.normalized()["physics"]):
            self.assertEqual(physics["source"], source)
            self.assertEqual(physics["boundary"]["left"]["temperature"], temperature)

    def test_invalid_piecewise_source_does_not_mutate_state(self):
        session = _FillSession(lambda _: "")
        response = session.set_piecewise_source({
            "branches": [{"t_start": 0, "t_end": 2, "value": 100},
                         {"t_start": 1, "t_end": 3, "value": 200}],
            "default": 0,
        })

        self.assertIn("分段体热源参数校验失败", response)
        self.assertEqual(session.state, {"problem": {"type": "steady_heat"}})

    def test_piecewise_source_does_not_get_discarded_with_gmsh(self):
        session = _FillSession(lambda _: "")
        session.set_fields({"dim": 2, "size": [1.0, 1.0], "conductivity": 50,
                            "density": 7800, "specific_heat": 500})
        session.use_gmsh_mesh({})
        session.set_piecewise_source({"branches": [{"t_start": 0, "t_end": 0.2, "value": 10}], "default": 0})
        session.set_transient({"t_end": 0.5, "dt": 0.1, "initial_temperature": 20})

        response, result = session.finalize()

        self.assertIsNone(result)
        self.assertIn("Gmsh", response)
        self.assertEqual(session.state["domain"]["mesh"]["backend"], "gmsh")
        self.assertEqual(session.state["physics"]["source"]["type"], "piecewise")

    def test_conductivity_cannot_use_time(self):
        session = _FillSession(lambda _: "")
        response = session.set_fields({"conductivity": {"type": "expression", "expression": "1+t"}})

        self.assertIn("不能包含 t", response)
        self.assertEqual(session.state, {"problem": {"type": "steady_heat"}})

    def test_conductivity_formula_does_not_get_folded_or_discarded_with_gmsh(self):
        conductivity = {"type": "expression", "expression": "1+x"}
        for region in (None, {"name": "solid", "conductivity": 1}):
            with self.subTest(region=region):
                session = _FillSession(lambda _: "")
                session.set_fields({"dim": 2, "size": [1.0, 1.0], "conductivity": conductivity})
                session.set_boundary({"face": "left", "type": "dirichlet", "temperature": 20})
                if region is None:
                    session.use_gmsh_mesh({})
                else:
                    session.add_region(region)

                response, result = session.finalize()

                self.assertIsNone(result)
                self.assertIn("公式导热系数", response)
                self.assertIn("gmsh", response.lower())
                self.assertEqual(session.state["domain"]["mesh"]["backend"], "gmsh")
                self.assertEqual(session.state["physics"]["material"]["conductivity"], conductivity)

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
