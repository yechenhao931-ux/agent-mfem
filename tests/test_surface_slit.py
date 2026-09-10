import copy
import unittest

from pydantic import ValidationError

from agent_mfem.agent.intent_parser import _FillSession
from agent_mfem.dsl import HeatDSL, render, sanity_check
from agent_mfem.repair.deterministic import autofix_schema


def _raw_slit(*, resolution=None, dt=0.005) -> dict:
    return {
        "problem": {"type": "transient_heat"},
        "domain": {
            "dim": 3,
            "shape": "box",
            "size": [0.1, 0.05, 0.002],
            "mesh": {
                "element": "hex",
                "resolution": resolution or [50, 25, 2],
            },
        },
        "physics": {
            "material": {
                "conductivity": 1.4,
                "density": 2200.0,
                "specific_heat": 740.0,
            },
            "initial_temperature": 20.0,
            "surface_sources": [
                {
                    "type": "slit",
                    "face": "top",
                    "peak_flux": 1000.0,
                    "length": 0.04,
                    "width": 0.01,
                    "angle_deg": 90.0,
                    "center": [0.01, 0.025],
                    "velocity": [0.1, 0.0],
                    "active_time": [0.0, 0.8],
                }
            ],
            "boundary": {
                "top": {"type": "convection", "h": 8.0, "t_inf": 20.0}
            },
        },
        "numerics": {"time": {"t_end": 1.0, "dt": dt}},
    }


class SlitSchemaTest(unittest.TestCase):
    def test_valid_moving_slit(self) -> None:
        dsl = HeatDSL.from_dict(_raw_slit())
        src = dsl.physics.surface_sources[0]
        self.assertEqual(src.face, "top")
        self.assertEqual(src.center, [0.01, 0.025])

    def test_slit_requires_3d(self) -> None:
        raw = _raw_slit()
        raw["domain"].update(dim=2, shape="rectangle", size=[0.1, 0.05])
        raw["domain"]["mesh"].update(element="quad", resolution=[50, 25])
        with self.assertRaisesRegex(ValidationError, "require a 3D domain"):
            HeatDSL.from_dict(raw)

    def test_moving_slit_requires_transient(self) -> None:
        raw = _raw_slit()
        raw["problem"]["type"] = "steady_heat"
        raw["physics"].pop("initial_temperature")
        raw["numerics"].pop("time")
        with self.assertRaisesRegex(ValidationError, "needs transient_heat"):
            HeatDSL.from_dict(raw)

    def test_slit_cannot_share_dirichlet_face(self) -> None:
        raw = _raw_slit()
        raw["physics"]["boundary"]["top"] = {
            "type": "dirichlet",
            "temperature": 20.0,
        }
        with self.assertRaisesRegex(ValidationError, "cannot be applied on Dirichlet"):
            HeatDSL.from_dict(raw)

    def test_edge_smoothing_is_bounded_by_slit_size(self) -> None:
        raw = _raw_slit()
        raw["physics"]["surface_sources"][0]["edge_smoothing"] = 0.006
        with self.assertRaisesRegex(ValidationError, "must not exceed half"):
            HeatDSL.from_dict(raw)


class SlitRenderTest(unittest.TestCase):
    def test_dynamic_slit_is_a_reassembled_boundary_load(self) -> None:
        code = render(HeatDSL.from_dict(_raw_slit())).code
        self.assertIn("BoundaryLFIntegrator(qslit_0), mk_slit_0", code)
        self.assertIn("qslit_0.SetTime(n * dt)", code)
        self.assertIn("bdynamic.Assemble()", code)
        self.assertNotIn("DomainLFIntegrator(qslit_0)", code)
        self.assertIn("BoundaryMassIntegrator(h_top)", code)
        self.assertIn("if (t < 0.0 || t > 0.8) return 0.0", code)

    def test_surface_slit_coexists_with_gmsh_regions(self) -> None:
        raw = _raw_slit()
        raw["domain"]["mesh"].update(backend="gmsh", geometry="generate")
        raw["physics"].pop("material")
        raw["physics"]["regions"] = [
            {
                "name": "substrate",
                "conductivity": 1.4,
                "density": 2200.0,
                "specific_heat": 740.0,
            }
        ]
        code = render(HeatDSL.from_dict(raw)).code
        self.assertIn("PWConstCoefficient k_coef", code)
        self.assertIn("BoundaryLFIntegrator(qslit_0)", code)

    def test_smoothed_slit_emits_tanh_edge_profile(self) -> None:
        raw = _raw_slit()
        raw["physics"]["surface_sources"][0]["edge_smoothing"] = 0.001
        code = render(HeatDSL.from_dict(raw)).code
        self.assertIn("tanh((xi +", code)
        self.assertIn("tanh((eta +", code)


class SlitSanityTest(unittest.TestCase):
    def test_well_resolved_slit_has_no_slit_warning(self) -> None:
        report = sanity_check(HeatDSL.from_dict(_raw_slit()))
        codes = {issue.code for issue in report.issues}
        self.assertNotIn("slit_surface_underresolved", codes)
        self.assertNotIn("moving_slit_understepped", codes)

    def test_coarse_mesh_and_dt_are_reported(self) -> None:
        report = sanity_check(
            HeatDSL.from_dict(_raw_slit(resolution=[10, 5, 1], dt=0.2))
        )
        by_code = {issue.code: issue for issue in report.issues}
        self.assertEqual(by_code["slit_surface_underresolved"].level, "warning")
        self.assertEqual(by_code["moving_slit_understepped"].level, "warning")
        self.assertEqual(
            by_code["slit_surface_underresolved"].suggestion["field"],
            "domain.mesh.resolution",
        )


class SlitIntentAndRepairTest(unittest.TestCase):
    def test_intent_tool_builds_surface_source_and_switches_transient(self) -> None:
        sess = _FillSession(lambda _questions: "")
        sess.set_fields(
            {
                "dim": 3,
                "size": [0.1, 0.05, 0.002],
                "conductivity": 1.4,
                "density": 2200.0,
                "specific_heat": 740.0,
            }
        )
        msg = sess.set_slit_surface_source(
            {
                "face": "top",
                "peak_flux": 1000.0,
                "length": 0.04,
                "width": 0.01,
                "angle_deg": 90.0,
                "edge_smoothing": 0.001,
                "center": [0.01, 0.025],
                "velocity": [0.1, 0.0],
                "active_time": [0.0, 0.8],
            }
        )
        sess.set_transient(
            {"t_end": 1.0, "dt": 0.005, "initial_temperature": 20.0}
        )
        status, result = sess.finalize()
        self.assertIn("已转瞬态", msg)
        self.assertEqual(status, "DONE")
        self.assertEqual(result.dsl.physics.surface_sources[0].type, "slit")
        self.assertEqual(result.dsl.physics.surface_sources[0].edge_smoothing, 0.001)

    def test_schema_autofix_flips_ready_moving_slit_to_transient(self) -> None:
        raw = _raw_slit()
        raw["problem"]["type"] = "steady_heat"
        fixed = autofix_schema(copy.deepcopy(raw))
        self.assertIsNotNone(fixed)
        patched, proposal = fixed
        self.assertEqual(patched["problem"]["type"], "transient_heat")
        self.assertIn("移动/定时热源", proposal.rationale)


if __name__ == "__main__":
    unittest.main()
