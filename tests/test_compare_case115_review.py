"""A stopped model trial must not terminate or be repeated by the batch driver."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from scripts import compare_case115_review as comparison


class ComparisonTests(unittest.IsolatedAsyncioTestCase):
    async def test_null_error_continues_and_resume_reuses_completed_trials(self):
        result = {"status": "halt", "reason": "reviewer_stopped", "error": None,
                  "selected_round": None, "rounds": [], "repairs": 0, "review_calls": 1,
                  "spatial_checks": 0, "rollbacks": 0}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(comparison, "probe_field", side_effect=lambda _m, _g, points, **kw: [20.]*len(points)), \
                patch.object(comparison, "run_result_review", new_callable=AsyncMock, return_value=result) as run, \
                redirect_stdout(io.StringIO()):
            work = Path(tmp)
            args = SimpleNamespace(temperature=1.0, repeats=2)
            self.assertEqual(await comparison.run(args, work), 0)
            self.assertEqual(run.await_count, 4)
            self.assertEqual(await comparison.run(args, work), 0)
            self.assertEqual(run.await_count, 4)
            rows = json.loads((work/"runs.json").read_text())
            self.assertEqual(len(rows), 4)
            self.assertFalse(any(r["experiment_success"] for r in rows))
            args.temperature = .1
            with self.assertRaisesRegex(ValueError, "different protocol"):
                await comparison.run(args, work)
