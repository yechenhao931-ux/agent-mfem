"""Evidence classification for the mixed through-hole/enclosed-cavity benchmark."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import verify_case120 as verify


class Case120Tests(unittest.TestCase):
    def test_parse_geometry_ignores_labels_but_detects_swapped_depths(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "parsed_dsl.json"
            self.assertEqual(verify.inspect_dsl(path)["status"], "missing")
            raw = verify.HeatDSL.model_validate_json(verify.EXAMPLE.read_text()).normalized()
            boxes = raw["domain"]["voids"]
            boxes.reverse()
            boxes[0]["name"] = "different"
            verify.save(path, raw)
            self.assertEqual(verify.inspect_dsl(path)["status"], "pass")
            for key in ("min", "max"):
                boxes[0][key][2], boxes[1][key][2] = boxes[1][key][2], boxes[0][key][2]
            verify.save(path, raw)
            self.assertEqual(verify.inspect_dsl(path)["status"], "fail")

    def test_generated_mesh_does_not_stand_in_for_delivered_geometry(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "input.msh").touch()
            with patch.object(verify, "audit_mesh", return_value={"pass": True}) as audit:
                self.assertFalse(verify.audit_run("checker", run))
            audit.assert_called_once_with("checker", run / "input.msh")
            report = json.loads((run / "topology.json").read_text())
            self.assertTrue(report["gmsh_input"]["pass"])
            self.assertIsNone(report["mesh"])
            for name in ("solution.mesh", "solution.gf"):
                (run / name).touch()
            with patch.object(verify, "audit_mesh", return_value={"pass": False}) as audit:
                self.assertFalse(verify.audit_run("checker", run))
            audit.assert_called_once_with("checker", run / "solution.mesh")
            self.assertEqual(json.loads((run / "topology.json").read_text())["geometry_status"], "fail")
