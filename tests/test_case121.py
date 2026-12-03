import json
import unittest

from agent_mfem.runner import is_built, mfem_dir
from scripts import verify_case121 as verify


class StackedCavityTests(unittest.TestCase):
    def test_independent_paired_field_reloads_and_contains_both_septa(self):
        manifest = json.loads((verify.CASE/"reference.json").read_text())
        self.assertEqual(manifest["files_sha256"], {name: verify.digest(verify.CASE/name)
                                                   for name in verify.REFERENCE_FILES})
        audit = verify.audit_mesh(verify.CASE/"ref.mesh")
        self.assertTrue(audit["pass"], audit["failed_checks"])
        self.assertEqual(audit["boundary_shell_euler"], [-2, 2, 2, 2, 2])

    @unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
    def test_reference_temperature_probes(self):
        probes = verify.field_probes(verify.CASE/"ref.gf")
        self.assertTrue(probes["occupancy_pass"])
        self.assertTrue(probes["end_temperatures_pass"])

    def test_misplaced_cavities_and_wrong_cooled_face_are_separate_errors(self):
        raw = verify.HeatDSL.model_validate_json(verify.EXAMPLE.read_text()).normalized()
        raw["domain"]["voids"].reverse()
        self.assertEqual(verify.dsl_checks(raw), {"geometry": True, "boundary": True})
        boundary = raw["physics"]["boundary"]
        boundary["top"], boundary["bottom"] = boundary["bottom"], boundary["top"]
        self.assertEqual(verify.dsl_checks(raw), {"geometry": True, "boundary": False})
        box = next(v for v in raw["domain"]["voids"] if v["name"] == "R_upper")
        box["min"][2], box["max"][2] = -.003, .003
        self.assertFalse(verify.dsl_checks(raw)["geometry"])
