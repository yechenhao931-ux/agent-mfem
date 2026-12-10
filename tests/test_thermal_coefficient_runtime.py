"""MFEM validation of spatial k and space-time Dirichlet data."""

import math
from pathlib import Path
import tempfile
import unittest

from agent_mfem.dsl import HeatDSL, render
from agent_mfem.probe import probe_field
from agent_mfem.runner import is_built, mfem_dir, probe_dsl


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _formula(expression):
    return {"type": "expression", "expression": expression}


@unittest.skipUnless(is_built(mfem_dir()), "MFEM is not built")
class ThermalCoefficientRuntimeTests(unittest.TestCase):
    def _solve_and_sample(self, dsl, points):
        with tempfile.TemporaryDirectory() as folder:
            workdir = Path(folder)
            result = probe_dsl(dsl, workdir, dump_solution=True, estimate_error=True, timeout=60)
            self.assertTrue(result.ok, result.compile_log + result.stderr)
            self.assertTrue(result.diag["converged"], result.diag)
            name = dsl.output.name
            return probe_field(workdir / f"{name}.mesh", workdir / f"{name}.gf", points)

    def test_public_manufactured_heat_tasks(self):
        axis = [i / 49 for i in range(50)]
        points = [(x, y) for y in axis for x in axis]
        for name, spatial, frequency, decay in (
            ("heat_variable_kappa", math.sin, 2 * math.pi, 1),
            ("heat_longer", math.cos, math.pi, 2),
        ):
            with self.subTest(case=name):
                dsl = HeatDSL.model_validate_json((EXAMPLES / f"{name}.json").read_text())
                expected = [math.exp(-decay * dsl.numerics.time.t_end)
                            * spatial(frequency * x) * spatial(frequency * y) for x, y in points]
                actual = self._solve_and_sample(dsl, points)
                rel_l2 = math.sqrt(sum((a - b)**2 for a, b in zip(actual, expected))
                                   / sum(v**2 for v in expected))
                self.assertLess(rel_l2, 0.002)

    def test_variable_k_and_boundary_together_on_shifted_domain(self):
        points = [(1, -0.3), (1.2, -0.9), (1.7, -0.2), (2, -0.4)]
        for transient in (False, True):
            with self.subTest(transient=transient):
                # T = 10 + (1+t)(x+2y) is exactly representable in P1.
                # div(k grad T) = 5(1+t) for k = 3+x+2y, and backward Euler is exact in t.
                value = _formula("10+(1+t)*(x+2*y)" if transient else "10+x+2*y")
                physics = {
                    "material": {"conductivity": _formula("3+x+2*y"),
                                 "density": 1.0, "specific_heat": 1.0},
                    "source": _formula("x+2*y-5*(1+t)") if transient else {"type": "constant", "value": -5},
                    "boundary": {face: {"type": "dirichlet", "temperature": value}
                                 for face in ("left", "right", "bottom", "top")},
                }
                numerics = {"solver": {"tol": 1e-11}}
                if transient:
                    physics["initial_temperature"] = _formula("10+x+2*y")
                    numerics["time"] = {"t_end": 0.2, "dt": 0.05}
                dsl = HeatDSL.model_validate({
                    "problem": {"type": "transient_heat" if transient else "steady_heat"},
                    "domain": {"dim": 2, "shape": "rectangle", "size": [1, 1], "origin": [1, -1],
                               "mesh": {"element": "quad", "resolution": [6, 6]}},
                    "physics": physics,
                    "numerics": numerics,
                })
                code = render(dsl).code
                self.assertIn("FunctionCoefficient k_coef", code)
                if transient:
                    self.assertIn("v.SetTime(t);", code)
                    self.assertIn("r -= Mdelta_Td", code)
                scale = 1.2 if transient else 1.0
                for (x, y), temp in zip(points, self._solve_and_sample(dsl, points)):
                    self.assertAlmostEqual(temp, 10 + scale * (x + 2*y), delta=1e-7)


if __name__ == "__main__":
    unittest.main()
