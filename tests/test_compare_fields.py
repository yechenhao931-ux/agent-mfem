"""Temperature agreement must not hide mismatched sampled solid domains."""

import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.compare_fields import score
from scripts.repeat_case import _flatten, _report, _split


class GeometryScoreTest(unittest.TestCase):
    def _score(self, reference, agent):
        points = [(i / len(reference), 0.5) for i in range(len(reference))]
        with patch("scripts.compare_fields._find_pair", return_value=(Path("x.mesh"), Path("x.gf"))), \
             patch("scripts.compare_fields._time_guard", return_value=(None, [])), \
             patch("scripts.compare_fields._bbox", return_value=([0, 0], [1, 1])), \
             patch("scripts.compare_fields.sample_grid", return_value=points), \
             patch("scripts.compare_fields.probe_field", side_effect=[reference, agent]):
            return score(Path("ref"), Path("agent"))

    def test_filled_cavity_is_not_a_perfect_temperature_score(self):
        with self.assertRaisesRegex(ValueError, "多出 1 个实体点"):
            self._score([20, None, 100], [20, 60, 100])

    def test_missing_solid_is_also_rejected(self):
        with self.assertRaisesRegex(ValueError, "缺失 1 个参考实体点"):
            self._score([20, 60, 100], [20, None, 100])

    def test_matching_cavities_are_scored_in_the_solid_only(self):
        result = self._score([20, None, 100], [21, None, 99])
        self.assertEqual((result.located, result.probed, result.missed), (2, 3, 0))
        self.assertEqual((result.rms, result.max, result.span), (1, 1, 80))

    def test_no_located_points_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "没有任何探针点"):
            self._score([None, None], [None, None])

    def test_voids_are_physics_not_free_discretization_choices(self):
        physics, numerics = _split(_flatten({"domain": {"voids": [{"name": "hole"}],
                                                       "mesh": {"resolution": [20, 10, 2]}}}))
        self.assertIn("domain.voids", physics)
        self.assertNotIn("domain.voids", numerics)

    def test_failed_run_with_stale_zero_error_field_cannot_pass(self):
        result = self._score([20, 100], [20, 100])
        run = {"status": "error", "score": result, "halt_reason": "failed",
               "dsl": None, "parse_rounds": None, "attempts": 0, "asked": [], "seconds": 0}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _report([run], 0.0834)
        self.assertNotIn("PASS", output.getvalue())
        self.assertIn("0/1", output.getvalue())
