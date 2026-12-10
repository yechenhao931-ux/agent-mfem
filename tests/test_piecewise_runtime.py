"""Backward Euler execution of piecewise sources and Dirichlet values."""

from pathlib import Path
import tempfile
import unittest

from agent_mfem.acceptance_artifacts import read_series, sample_vtu
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.runner import is_built, mfem_dir, probe_dsl


def _formula(expression):
    return {"type": "expression", "expression": expression}


def _piecewise(before, after, stop=0.25):
    return {"type": "piecewise", "branches": [{"t_start": 0.0, "t_end": stop, "value": before}],
            "default": after}


def _raw_heat_model():
    boundary = _piecewise(_formula("20+x+2*y+t"), _formula("20+x+2*y+2*t-0.125"))
    return {
        "problem": {"type": "transient_heat"},
        "domain": {"dim": 2, "shape": "rectangle", "size": [1, 1],
                   "mesh": {"element": "quad", "resolution": [4, 4]}},
        "physics": {
            "material": {"conductivity": 1, "density": 2, "specific_heat": 3},
            "initial_temperature": _formula("20+x+2*y"),
            "source": _piecewise(_formula("sqrt(36)+log(exp(1))-abs(-1)"), 12),
            "boundary": {face: {"type": "dirichlet", "temperature": boundary}
                         for face in ("left", "right", "bottom", "top")},
        },
        "numerics": {"time": {"dt": 0.125, "t_end": 0.5}, "solver": {"tol": 1e-11}},
        "output": {"name": "piecewise", "save_every": 1},
    }


class PiecewiseTimeSamplingTests(unittest.TestCase):
    def test_sanity_warns_on_a_pulse_skipped_by_the_time_grid(self):
        raw = _raw_heat_model()
        raw["physics"]["source"]["branches"][0].update(t_start=0.05, t_end=0.1)
        report = sanity_check(HeatDSL.from_dict(raw))
        warnings = [issue for issue in report.warnings if issue.code == "piecewise_branch_unsampled"]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].value["path"], "physics.source")


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class PiecewiseRuntimeTests(unittest.TestCase):
    def test_backward_euler_samples_default_at_the_switch(self):
        # T is affine in space. The prescribed affine solution thus has zero diffusion.
        # At t=0.25 the right-endpoint load jumps from 6 to 12; with rho*c=6 this
        # gives a 0.25 increment in that step. These are exact discrete values.
        dsl = HeatDSL.from_dict(_raw_heat_model())
        points = [(0.0, 0.4), (0.25, 0.5), (0.57, 0.32), (1.0, 0.7)]
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder).resolve()
            run = probe_dsl(dsl, work, dump_solution=True, timeout=60)
            self.assertTrue(run.ok, run.compile_log + run.stderr)
            self.assertTrue(run.diag["converged"], run.diag)
            frames = dict(read_series(work, work / "piecewise" / "piecewise.pvd"))
            for time, increment in ((0.0, 0.0), (0.125, 0.125), (0.25, 0.375),
                                    (0.375, 0.625), (0.5, 0.875)):
                with self.subTest(time=time):
                    values = sample_vtu(frames[time], points, 2)
                    for (x, y), actual in zip(points, values):
                        self.assertAlmostEqual(actual, 20 + x + 2*y + increment, delta=1e-7)


if __name__ == "__main__":
    unittest.main()
