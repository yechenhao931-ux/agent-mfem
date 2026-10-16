"""Case109 regressions: boundary energy, parser coverage, and repair intent.

Scripted tool calls exercise guards without invoking a remote model.
"""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.agent.dsl_fixer import repair
from agent_mfem.agent.intent_parser import _FillSession, parse_intent
from agent_mfem.diagnose import Diagnosis, phys_check
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import _apply_proposal, run_from_intent
from test_accuracy import ScriptedLLM, report
from test_intent_snapshot import ScriptedLLM as ParserLLM, calls

ROOT = Path(__file__).resolve().parents[1]


def case109():
    return HeatDSL.from_dict(json.loads(
        (ROOT / "examples/steady_heat_stepped_pockets_3d.json").read_text()))


def physical_diagnosis():
    return Diagnosis("physical", "A", "out_of_bounds", "test failure",
                     ["physics", "numerics.solver"])


class BoundaryEnergyTests(unittest.TestCase):
    def test_correct_case109_reference_is_not_rejected_as_unheated(self):
        result = phys_check({"converged": True, "nonfinite_nodes": 0,
                             "T_min": 82.76719175740088,
                             "T_max": 84.10829236996095}, case109())
        self.assertTrue(result.ok, result.failures)
        self.assertIsNone(result.expected_bounds)

    def test_both_flux_signs_invalidate_ambient_only_envelope(self):
        for flux, temperature in ((-10000, 83), (10000, -33)):
            with self.subTest(flux=flux):
                dsl = case109()
                dsl.physics.boundary["bottom"].flux = flux
                result = phys_check({"converged": True, "T_min": temperature,
                                     "T_max": temperature + 1}, dsl)
                self.assertTrue(result.ok, result.failures)

    def test_zero_flux_retains_unheated_temperature_check(self):
        dsl = case109()
        dsl.physics.boundary["bottom"].flux = 0
        result = phys_check({"converged": True, "T_min": 82, "T_max": 84}, dsl)
        self.assertFalse(result.ok)
        self.assertEqual(result.expected_bounds, (25, 25))
        self.assertIn("out_of_bounds", result.failures[0])

    def test_heating_does_not_disable_solver_or_blowup_checks(self):
        for diag, failure in (({"converged": False}, "not_converged"),
                              ({"converged": True, "nonfinite_nodes": 1}, "nonfinite"),
                              ({"converged": True, "T_min": 1e8, "T_max": 1e8}, "blowup")):
            with self.subTest(failure=failure):
                result = phys_check(diag, case109())
                self.assertFalse(result.ok)
                self.assertIn(failure, " ".join(result.failures))


class ThermalRepairTests(unittest.IsolatedAsyncioTestCase):
    async def test_bad_boundary_patch_is_rejected_then_numerical_fix_is_allowed(self):
        before = case109()
        llm = ScriptedLLM([
            [("physics.boundary.bottom", {"type": "dirichlet", "temperature": 25})],
            [("numerics.solver.max_iter", 20000)],
        ])
        result = await repair(llm, before, physical_diagnosis(), max_rounds=2)
        self.assertEqual(result.rounds, 2)
        self.assertEqual(result.dsl.physics, before.physics)
        self.assertEqual(result.dsl.numerics.solver.max_iter, 20000)
        self.assertTrue(any("physics.boundary" in (m.get("content") or "")
                            and m["role"] == "tool" for m in llm.requests[1]))

    async def test_parent_replacement_cannot_bypass_boundary_guard(self):
        before = case109()
        physics = copy.deepcopy(before.normalized()["physics"])
        physics["boundary"]["bottom"] = {"type": "neumann", "flux": 0}
        llm = ScriptedLLM([[("physics", physics)]])
        result = await repair(llm, before, physical_diagnosis(), max_rounds=1)
        self.assertIsNone(result.dsl)
        self.assertIn("physics.boundary", result.error)
        self.assertEqual(before.physics.boundary["bottom"].flux, -10000)

    async def test_source_and_cooling_changes_are_blocked(self):
        for path, value in (("physics.boundary.bottom.flux", -1000),
                            ("physics.boundary.top.h", 800),
                            ("physics.regions.0.source", 0)):
            with self.subTest(path=path):
                before = case109()
                before.physics.regions[0].source = 1e6
                llm = ScriptedLLM([[(path, value)]])
                result = await repair(llm, before, physical_diagnosis(), max_rounds=1)
                self.assertIsNone(result.dsl)

    async def test_global_and_surface_sources_cannot_be_removed(self):
        cases = [
            ("gaussian_source_moving_2d.json", "physics.source.amplitude", 0),
            ("transient_heat_slit_multi_through_holes_3d.json", "physics.surface_sources", []),
        ]
        for filename, path, value in cases:
            with self.subTest(path=path):
                before = HeatDSL.from_dict(json.loads((ROOT / "examples" / filename).read_text()))
                result = await repair(ScriptedLLM([[(path, value)]]), before,
                                      physical_diagnosis(), max_rounds=1)
                self.assertIsNone(result.dsl)

    async def test_material_unit_correction_is_still_possible(self):
        result = await repair(ScriptedLLM([[("physics.regions.0.conductivity", 150)]]),
                              case109(), physical_diagnosis(), max_rounds=1)
        self.assertIsNotNone(result.dsl)

    def test_deterministic_proposal_has_same_boundary_guard(self):
        proposal = SimpleNamespace(changes=[("physics.boundary.bottom",
                                            {"type": "dirichlet", "temperature": 25})],
                                   rationale="invalid repair")
        self.assertIsNone(_apply_proposal(case109(), proposal, ["physics"]))

    async def test_flow_preserves_input_and_passes_original_intent_to_repair(self):
        before = case109()
        llm = ScriptedLLM([[('physics.boundary.bottom',
                            {"type": "dirichlet", "temperature": 25})]] * 4)
        parsed = SimpleNamespace(dsl=before, assumptions=[], rounds=1)
        intent = "底面必须持续输入 20 W，禁止改变物理条件。"
        with tempfile.TemporaryDirectory() as directory, \
                patch("agent_mfem.flow.pipeline.parse_intent", return_value=parsed), \
                patch("agent_mfem.flow.pipeline.runner.probe_dsl",
                      return_value=report(T_min=1e8, T_max=1e8)) as probe:
            result = await run_from_intent(intent, llm, directory, enable_sanity=False,
                                           accuracy_policy=AccuracyPolicy(enabled=False))
        self.assertEqual(result["status"], "halt")
        self.assertEqual(result["dsl"].physics.boundary["bottom"].flux, -10000)
        self.assertEqual(probe.call_count, 1)
        self.assertTrue(any(intent in (m.get("content") or "") for m in llm.requests[0]))


class FileBoundaryCoverageTests(unittest.TestCase):
    def test_file_mesh_cannot_finalize_with_implicit_side_insulation(self):
        session = _FillSession(lambda _: self.fail("All physical inputs are supplied"))
        session.set_fields({"dim": 3, "size": [.05, .04, .008], "element": "tet"})
        session.use_geo_file({"geo_file": "case/case109/geometry.geo"})
        session.add_region({"name": "solid", "conductivity": 160})
        session.set_boundary({"face": "bottom", "type": "neumann", "flux": -10000})
        session.set_boundary({"face": "top", "type": "convection", "h": 80, "t_inf": 25})
        message, result = session.finalize()
        self.assertIsNone(result)
        for face in ("left", "right", "front", "back"):
            self.assertIn(face, message)
            session.set_boundary({"face": face, "type": "convection", "h": 80, "t_inf": 25})
        message, result = session.finalize()
        self.assertIsNotNone(result, message)
        self.assertEqual(result.dsl.physics.boundary, case109().physics.boundary)

    def test_parser_recovers_from_early_finalize_without_guessing_boundary_values(self):
        llm = ParserLLM([
            calls(("set_fields", {"dim": 3, "size": [.05, .04, .008], "element": "tet"}),
                  ("use_geo_file", {"geo_file": "case/case109/geometry.geo"}),
                  ("add_region", {"name": "solid", "conductivity": 160}),
                  ("set_boundary", {"face": "bottom", "type": "neumann", "flux": -10000}),
                  ("set_boundary", {"face": "top", "type": "convection", "h": 80, "t_inf": 25}),
                  ("finalize", {})),
            calls(*[("set_boundary", {"face": face, "type": "convection", "h": 80, "t_inf": 25})
                    for face in ("left", "right", "front", "back")], ("finalize", {})),
        ])
        result = asyncio.run(parse_intent(llm, (ROOT / "case/case109/prompt.txt").read_text(),
                                          max_rounds=2))
        self.assertEqual(result.rounds, 2)
        self.assertEqual(result.dsl.physics.boundary, case109().physics.boundary)
