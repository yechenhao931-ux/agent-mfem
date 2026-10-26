import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from agent_mfem.accuracy import AccuracyPolicy, constrain_policy
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.runner import is_built, mfem_dir
from scripts.verify_case113 import CASE, EXAMPLE, point_check, verify


class Case113ModelTest(unittest.TestCase):
    def test_physics_and_adaptive_permissions(self):
        dsl = HeatDSL.from_dict(json.loads(EXAMPLE.read_text()))
        self.assertEqual(dsl.domain.size, [.6, 1.])
        self.assertEqual(dsl.physics.material.conductivity, 52)
        self.assertEqual(dsl.physics.source.value, 0)
        boundary = dsl.physics.boundary
        self.assertEqual(boundary["bottom"].temperature, 100)
        self.assertEqual(boundary["left"].flux, 0)
        for face in ("right", "top"):
            self.assertEqual((boundary[face].h, boundary[face].t_inf), (750, 0))
        self.assertFalse([i for i in sanity_check(dsl).issues if i.level == "error"])
        prompt = (CASE / "prompt.txt").read_text()
        policy = constrain_policy(AccuracyPolicy(), prompt)
        self.assertTrue(policy.allow_mesh_refinement)
        self.assertTrue(policy.allow_order_increase)
        self.assertNotIn("18.3", prompt)

    def test_external_target_accepts_and_rejects(self):
        self.assertTrue(point_check(18.3)["passed"])
        self.assertTrue(point_check(18.254)["passed"])
        for value in (0., 22.4, 19.22, None, float("nan"), float("inf")):
            self.assertFalse(point_check(value)["passed"])


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class Case113IntegrationTest(unittest.TestCase):
    def test_independent_reference_and_agent_renderer(self):
        with tempfile.TemporaryDirectory(prefix="case113_test_") as folder:
            report = verify(Path(folder))
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["llm_calls"], 0)
            self.assertAlmostEqual(report["reference_field_relative_max_change"],
                                   report["reference_field_max_change_K"] / report["reference_span_K"])
            candidate = report["candidates"]["candidate"]
            self.assertAlmostEqual(candidate["field_relative_max"],
                                   candidate["field_max_K"] / candidate["reference_span_K"])
            self.assertFalse(candidate["field_passed"])
            self.assertTrue(report["candidates"]["p2"]["field_passed"])
            self.assertTrue(list(Path(folder).rglob("*.pvd")))
            vtk_files = list(Path(folder).rglob("*.vtu"))
            self.assertTrue(vtk_files)
            for vtk in vtk_files:
                for array in ET.parse(vtk).iter("DataArray"):
                    self.assertEqual(array.get("format"), "ascii")


if __name__ == "__main__":
    unittest.main()
