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
from agent_mfem.runner import compile_and_run, is_built, mfem_dir, probe_dsl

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

    def test_sample_grid_avoids_this_mesh_s_nodes(self):
        from agent_mfem.probe import sample_grid

        nodal = self._nodal_field()
        pts = sample_grid([1.0, 1.0], 9)  # odd, so at most one hit per axis
        self.assertEqual(len(pts), 81)
        hits = [p for p in pts if tuple(round(c, 10) for c in p) in nodal]
        self.assertLessEqual(len(hits), 1, f"探针撞上网格节点: {hits}")


class TestSampleGridOffsetRule(unittest.TestCase):
    """The arithmetic behind `sample_grid`'s odd-n rule — no MFEM needed.

    A centre at (i+0.5)/n coincides with a node at j/m exactly when
    (2i+1)·m = 2·j·n. An even n lets that happen many times (n=40 against a
    32-cell mesh hits 8 times per axis, 4% of a 2D sample); an odd n forces
    n | (2i+1), which admits only i = (n-1)/2. These cases pin that down, since
    the earlier version of this test used n == m and passed for the wrong reason.
    """

    @staticmethod
    def _hits(n_probe: int, m_mesh: int, length: float = 0.1) -> int:
        from agent_mfem.probe import sample_grid

        probe = {round(p[0], 12) for p in sample_grid([length], n_probe)}
        nodes = {round(j * length / m_mesh, 12) for j in range(m_mesh + 1)}
        return len(probe & nodes)

    def test_odd_probe_count_hits_at_most_once_per_axis(self):
        for n in (17, 41, 101):
            for m in (16, 32, 50, 64, 100, 128):
                self.assertLessEqual(self._hits(n, m), 1, f"n={n} vs mesh {m}")

    def test_even_probe_count_is_why_the_default_is_odd(self):
        # Documents the failure the odd default exists to avoid.
        self.assertEqual(self._hits(40, 32), 8)
        self.assertEqual(self._hits(64, 128), 64)  # every point, when n divides m

    def test_defaults_are_odd(self):
        from scripts.compare_fields import _DEFAULT_PROBE as cmp_probe

        for dim, n in cmp_probe.items():
            self.assertEqual(n % 2, 1, f"{dim}D 默认探针数 {n} 应为奇数")


@unittest.skipUnless(is_built(mfem_dir()), f"MFEM not built at {mfem_dir()}")
class TestHighOrderTetReload(unittest.TestCase):
    def test_saved_refined_tet_field_preserves_polynomial_between_nodes(self):
        """Reload must not re-mark/permutate tetrahedra under an existing GF."""
        from agent_mfem.probe import probe_field

        with tempfile.TemporaryDirectory(prefix="test_tet_reload_") as temp:
            work = Path(temp)
            cpp = work / "polynomial.cpp"
            cpp.write_text(r'''
#include "mfem.hpp"
#include <string>
using namespace mfem;
double exact(const Vector &x)
{ return 1 + x(0) + 2*x(1)*x(1) + 3*x(2)*x(2)*x(2) + 4*x(0)*x(1); }
int main()
{
   Mesh mesh=Mesh::MakeCartesian3D(2,2,2,Element::TETRAHEDRON,1,1,1);
   mesh.UniformRefinement();
   mesh.Save("field.mesh",17);
   for(int p=3;p<=4;++p)
   {
      H1_FECollection fec(p,3); FiniteElementSpace fes(&mesh,&fec);
      GridFunction u(&fes); FunctionCoefficient f(exact); u.ProjectCoefficient(f);
      u.Save((std::string("p")+std::to_string(p)+".gf").c_str(),17);
   }
   std::cout << "===DIAG_BEGIN===\n{}\n===DIAG_END===\n";
}
''')
            rep = compile_and_run(cpp)
            self.assertTrue(rep.ok, rep.compile_log + rep.stderr)
            points = [(x, y, z) for x in [.13, .41, .79]
                      for y in [.17, .57, .83] for z in [.23, .61, .91]]
            for order in [3, 4]:
                with self.subTest(order=order):
                    values = probe_field(work / "field.mesh", work / f"p{order}.gf", points)
                    for (x, y, z), value in zip(points, values):
                        self.assertIsNotNone(value)
                        self.assertAlmostEqual(value, 1+x+2*y*y+3*z*z*z+4*x*y, places=11)


if __name__ == "__main__":
    unittest.main()
