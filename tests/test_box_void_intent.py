"""The NL tool path must preserve removed volumes, not invent air materials."""

import unittest

from agent_mfem.agent.intent_parser import _FillSession, parse_intent
from agent_mfem.dsl import build_geo
from agent_mfem.llm import Message, ToolCall


VOID = {"name": "cavity1", "min": [0.08, 0.03, 0.005],
        "max": [0.12, 0.07, 0.015]}
FIELDS = {"dim": 3, "size": [0.2, 0.1, 0.02], "conductivity": 50,
          "resolution": [20, 10, 2]}


def _fill(session):
    session.set_fields(FIELDS)
    session.set_boundary({"face": "left", "type": "dirichlet", "temperature": 100})
    session.set_boundary({"face": "right", "type": "dirichlet", "temperature": 20})


class BoxVoidIntentTest(unittest.TestCase):
    def test_void_tool_is_order_independent_and_defaults_to_tets(self):
        for first in (True, False):
            with self.subTest(void_first=first):
                session = _FillSession(lambda _: self.fail("Unexpected question"))
                if first:
                    session.add_box_void(VOID)
                _fill(session)
                if not first:
                    session.add_box_void(VOID)
                message, result = session.finalize()
                self.assertIsNotNone(result, message)
                dsl = result.dsl
                self.assertEqual(dsl.domain.voids[0].model_dump(), VOID)
                self.assertEqual(dsl.domain.mesh.element, "tet")
                self.assertEqual(dsl.domain.mesh.backend, "gmsh")
                self.assertEqual(len(dsl.physics.regions), 1)
                self.assertEqual(dsl.physics.regions[0].conductivity, 50)
                self.assertIn("BooleanDifference", build_geo(dsl))

    def test_named_void_can_be_corrected_without_duplication(self):
        session = _FillSession(lambda _: "")
        session.add_box_void(VOID)
        corrected = {**VOID, "max": [0.13, 0.07, 0.015]}
        session.add_box_void(corrected)
        self.assertEqual(session.state["domain"]["voids"], [corrected])

    def test_z_through_tool_keeps_both_openings(self):
        session = _FillSession(lambda _: "")
        _fill(session)
        through = {**VOID, "min": [0.08, 0.03, 0], "max": [0.12, 0.07, 0.02]}
        session.add_box_void(through)
        message, result = session.finalize()
        self.assertIsNotNone(result, message)
        self.assertEqual(result.dsl.domain.voids[0].model_dump(), through)
        self.assertIn("#bdr_7[] != 4", build_geo(result.dsl))

    def test_bad_void_does_not_mutate_existing_geometry(self):
        session = _FillSession(lambda _: "")
        session.add_box_void(VOID)
        self.assertIn("校验失败", session.add_box_void({**VOID, "min": [0, 0]}))
        self.assertEqual(session.state["domain"]["voids"], [VOID])

    def test_file_geometry_conflicts_in_both_tool_orders(self):
        session = _FillSession(lambda _: "")
        session.use_geo_file({"geo_file": "supplied.geo"})
        self.assertIn("不能", session.add_box_void(VOID))
        self.assertNotIn("voids", session.state["domain"])
        session = _FillSession(lambda _: "")
        session.add_box_void(VOID)
        self.assertIn("不能", session.use_geo_file({"geo_file": "supplied.geo"}))
        self.assertEqual(session.state["domain"]["mesh"]["geometry"], "generate")

    def test_unsupported_combinations_cannot_fall_back_to_solid(self):
        for kind in ("hex", "gaussian", "multimaterial"):
            with self.subTest(kind=kind):
                session = _FillSession(lambda _: "")
                _fill(session)
                session.add_box_void(VOID)
                session.use_gmsh_mesh({})
                if kind == "hex":
                    session.set_fields({"element": "hex"})
                elif kind == "gaussian":
                    session.set_gaussian_source({"amplitude": 1, "sigma": 0.01,
                                                 "center": [0.1, 0.05, 0.01]})
                else:
                    session.add_region({"name": "plate", "conductivity": 50})
                    session.add_region({"name": "air", "conductivity": 0.05,
                                        "box": [0.08, 0.03, 0.005, 0.12, 0.07, 0.015]})
                message, result = session.finalize()
                self.assertIsNone(result, message)
                self.assertEqual(session.state["domain"]["voids"], [VOID])
                self.assertFalse(any("回退" in item for item in session.assumptions))


class BoxVoidDispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_parser_binds_and_dispatches_void_tool(self):
        class ScriptedLLM:
            def bind_tools(self, tools):
                self.tools = tools
                return self

            async def invoke(self, messages):
                calls = [("set_fields", FIELDS), ("add_box_void", VOID),
                         ("set_boundary", {"face": "left", "type": "dirichlet",
                                           "temperature": 100}),
                         ("set_boundary", {"face": "right", "type": "dirichlet",
                                           "temperature": 20}), ("finalize", {})]
                return Message(role="assistant", tool_calls=[
                    ToolCall(id=str(i), name=name, arguments=args)
                    for i, (name, args) in enumerate(calls)])

        llm = ScriptedLLM()
        result = await parse_intent(llm, "三维薄板中挖掉封闭长方体", max_rounds=1)
        self.assertIn("add_box_void", [tool.name for tool in llm.tools])
        self.assertEqual(result.dsl.domain.voids[0].model_dump(), VOID)
        self.assertIn("BooleanDifference", build_geo(result.dsl))
