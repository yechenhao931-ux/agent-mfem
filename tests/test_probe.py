"""Does point evaluation of a solved field actually return the right numbers?

Verified against three properties that need no external reference:

1. At a node, u_h must equal that node's stored value — the Lagrange basis has
   phi_i(x_j) = delta_ij, so this pins the whole locate → invert → sum chain.
2. At a cell centre, a Q1 field must equal the mean of the cell's four corners:
   every corner shape function is exactly 1/4 there. This is the check that
   actually exercises interpolation, since (1) only probes the nodes.
3. Points outside the domain come back as None rather than as a wrong number.

Needs a built MFEM (it compiles and runs a generated solver), so the whole
module skips when none is configured.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_mfem.dsl import HeatDSL
from agent_mfem.runner import is_built, mfem_dir, probe_dsl

ROOT = Path(__file__).resolve().parent.parent

# A linear field on a coarse mesh: T = 100 at x=0, 0 at x=1, adiabatic top/bottom.
# Exactly representable in Q1, so property (2) below is checked against a field
# whose corner values are themselves exact.
_CASE = {
    "problem": {"type": "steady_heat"},
    "domain": {
        "dim": 2, "shape": "rectangle", "size": [1.0, 1.0],
        "mesh": {"element": "quad", "resolution": [8, 8]},
    },
    "physics": {
        "material": {"conductivity": 1.0},
        "source": {"value": 0.0},
        "boundary": {
            "left": {"type": "dirichlet", "temperature": 100.0},
            "right": {"type": "dirichlet", "temperature": 0.0},
        },
    },
    "numerics": {"fem": {"order": 1},
                 "solver": {"type": "cg", "preconditioner": "jacobi",
                            "tol": 1e-12, "max_iter": 2000}},
    "output": {"name": "probe_case"},
}


@unittest.skipUnless(is_built(mfem_dir()), f"MFEM not built at {mfem_dir()}")
class TestProbeField(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory
    workdir: Path

    @classmethod
    def setUpClass(cls) -> None:
        from agent_mfem.probe import probe_field

        cls.probe_field = staticmethod(probe_field)
        cls.tmp = tempfile.TemporaryDirectory(prefix="test_probe_")
        cls.workdir = Path(cls.tmp.name)
        dsl = HeatDSL.from_dict(_CASE)
        report = probe_dsl(dsl, cls.workdir, name="probe_case", dump_solution=True)
        if not report.ok:
            raise RuntimeError(f"setup solve failed: {report.compile_log or report.stderr}")
        cls.mesh = cls.workdir / "probe_case.mesh"
        cls.gf = cls.workdir / "probe_case.gf"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _nodal_field(self) -> dict[tuple[float, float], float]:
        """{(x, y): T} straight from the dumped files — dof index == vertex index."""
        lines = self.mesh.read_text().splitlines()
        i = lines.index("vertices")
        nv = int(lines[i + 1])
        coords = [tuple(round(float(c), 10) for c in lines[i + 3 + k].split())
                  for k in range(nv)]
        body = self.gf.read_text().splitlines()
        start = next(k for k, ln in enumerate(body) if ln.startswith("Ordering:")) + 1
        values = [float(v) for v in body[start:] if v.strip()]
        return dict(zip(coords, values))

    def test_at_nodes_returns_stored_values(self):
        nodal = self._nodal_field()
        pts = list(nodal)[::7]  # a spread-out sample, not just the first few
        got = self.probe_field(self.mesh, self.gf, pts)
        for p, g in zip(pts, got):
            self.assertIsNotNone(g, f"node {p} not located")
            self.assertAlmostEqual(g, nodal[p], places=12, msg=f"at node {p}")

    def test_at_cell_centre_equals_corner_mean(self):
        """The property that actually tests interpolation, not just lookup."""
        nodal = self._nodal_field()
        h = 1.0 / 8
        centres, expected = [], []
        for i in range(8):
            for j in range(8):
                x0, y0 = round(i * h, 10), round(j * h, 10)
                x1, y1 = round(x0 + h, 10), round(y0 + h, 10)
                corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
                centres.append((x0 + h / 2, y0 + h / 2))
                expected.append(sum(nodal[c] for c in corners) / 4)

        got = self.probe_field(self.mesh, self.gf, centres)
        self.assertEqual(len(got), 64)
        for p, g, want in zip(centres, got, expected):
            self.assertIsNotNone(g, f"centre {p} not located")
            self.assertAlmostEqual(g, want, places=12, msg=f"at centre {p}")

    def test_linear_field_is_reproduced_between_nodes(self):
        """T = 100(1-x) lies in the Q1 space, so it must be exact everywhere."""
        pts = [(0.0625, 0.3), (0.5, 0.5), (0.31, 0.77), (0.9375, 0.05)]
        got = self.probe_field(self.mesh, self.gf, pts)
        for (x, _y), g in zip(pts, got):
            self.assertAlmostEqual(g, 100.0 * (1.0 - x), places=9)

    def test_outside_the_domain_is_none(self):
        got = self.probe_field(self.mesh, self.gf, [(0.5, 0.5), (1.7, 0.5), (-0.3, 0.2)])
        self.assertIsNotNone(got[0])
        self.assertIsNone(got[1])
        self.assertIsNone(got[2])

    def test_sample_grid_avoids_mesh_nodes(self):
        from agent_mfem.probe import sample_grid

        nodal = self._nodal_field()
        pts = sample_grid([1.0, 1.0], 8)
        self.assertEqual(len(pts), 64)
        for p in pts:
            self.assertNotIn(tuple(round(c, 10) for c in p), nodal)


if __name__ == "__main__":
    unittest.main()
