"""The generated reference must be discoverable by the standard benchmark scorer."""
import json
from pathlib import Path
import tempfile
import unittest

from agent_mfem.probe import probe_field
from agent_mfem.runner import is_built, mfem_dir
from scripts.compare_fields import _find_pair, score
from scripts.run_case111_adaptive import check_ascii
from scripts.run_case112_result_review import prepare_reference


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class Case112ReferenceTest(unittest.TestCase):
    def test_standard_pair_exact_temperatures_and_ascii_export(self):
        with tempfile.TemporaryDirectory(prefix="test_case112_ref_") as temp:
            folder = Path(temp)
            prepare_reference(folder)
            mesh, field = _find_pair(folder)
            self.assertEqual(mesh.name, "ref.mesh")
            self.assertEqual(field.name, "ref.gf")
            points = [[.025, .02, .005], [.05, .02, .005], [.075, .02, .005]]
            values = probe_field(mesh, field, points)
            for actual, expected in zip(values, [75, 50, 25]):
                self.assertAlmostEqual(actual, expected, places=10)
            self.assertEqual(score(folder, folder, probe=5).max, 0)
            exported = check_ascii(folder / "case112_reference/case112_reference.pvd", field)
            self.assertLessEqual(exported["max_GF_difference_K"], 1e-4)
            self.assertEqual(json.loads((folder / "values.json").read_text())["through_power_W"], 20)


if __name__ == "__main__":
    unittest.main()
