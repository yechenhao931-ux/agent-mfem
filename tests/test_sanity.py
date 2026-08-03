from __future__ import annotations

import unittest

from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.dsl.schema import HeatDSL


def _steady_dsl(
    *,
    resolution: list[int],
    solver: dict | None = None,
) -> HeatDSL:
    data = {
        "problem": {"type": "steady_heat"},
        "domain": {
            "dim": 2,
            "shape": "rectangle",
            "size": [1.0, 1.0],
            "mesh": {
                "element": "quad",
                "resolution": resolution,
            },
        },
        "physics": {
            "material": {"conductivity": 10.0},
            "boundary": {
                "left": {"type": "dirichlet", "temperature": 100.0},
                "right": {"type": "dirichlet", "temperature": 0.0},
            },
        },
        "numerics": {
            "solver": solver or {},
        },
    }
    return HeatDSL.from_dict(data)


def _by_code(report, code):
    for issue in report.issues:
        if issue.code == code:
            return issue
    raise AssertionError(f"no issue with code {code!r}; got {[i.code for i in report.issues]}")


def _single_material_dsl(material: dict) -> HeatDSL:
    return HeatDSL.from_dict(
        {
            "problem": {"type": "steady_heat"},
            "domain": {
                "dim": 2,
                "shape": "rectangle",
                "size": [1.0, 1.0],
                "mesh": {"element": "quad", "resolution": [16, 16]},
            },
            "physics": {
                "material": material,
                "boundary": {
                    "left": {"type": "dirichlet", "temperature": 100.0},
                    "right": {"type": "dirichlet", "temperature": 0.0},
                },
            },
            "numerics": {"solver": {}},
        }
    )


def _two_region_dsl(steel_conductivity: float) -> HeatDSL:
    return HeatDSL.from_dict(
        {
            "problem": {"type": "steady_heat"},
            "domain": {
                "dim": 2,
                "shape": "rectangle",
                "size": [0.1, 0.1],
                "mesh": {
                    "element": "quad",
                    "resolution": [20, 20],
                    "backend": "gmsh",
                    "geometry": "generate",
                },
            },
            "physics": {
                "regions": [
                    {"name": "steel", "box": [0.0, 0.0, 0.1, 0.05], "conductivity": steel_conductivity},
                    {"name": "copper", "box": [0.0, 0.05, 0.1, 0.1], "conductivity": 400.0},
                ],
                "boundary": {
                    "bottom": {"type": "dirichlet", "temperature": 100.0},
                    "top": {"type": "dirichlet", "temperature": 0.0},
                },
            },
            "numerics": {"solver": {}},
        }
    )


def _transient_material_dsl(material: dict) -> HeatDSL:
    return HeatDSL.from_dict(
        {
            "problem": {"type": "transient_heat"},
            "domain": {
                "dim": 2,
                "shape": "rectangle",
                "size": [1.0, 1.0],
                "mesh": {"element": "quad", "resolution": [16, 16]},
            },
            "physics": {
                "material": material,
                "initial_temperature": 20.0,
                "boundary": {"left": {"type": "dirichlet", "temperature": 100.0}},
            },
            "numerics": {"solver": {}, "time": {"t_end": 1.0, "dt": 0.1}},
        }
    )


def _transient_time_dsl(
    *,
    dt: float,
    t_end: float,
    resolution: list[int] | None = None,
    material: dict | None = None,
    problem_type: str = "transient_heat",
) -> HeatDSL:
    # copper plate, 0.1 m square: alpha = 400/(8960*385) ≈ 1.16e-4 m^2/s
    return HeatDSL.from_dict(
        {
            "problem": {"type": problem_type},
            "domain": {
                "dim": 2,
                "shape": "rectangle",
                "size": [0.1, 0.1],
                "mesh": {"element": "quad", "resolution": resolution or [25, 25]},
            },
            "physics": {
                "material": material
                or {"conductivity": 400.0, "density": 8960.0, "specific_heat": 385.0},
                "initial_temperature": 20.0,
                "boundary": {"left": {"type": "dirichlet", "temperature": 500.0}},
            },
            "numerics": {"solver": {}, "time": {"t_end": t_end, "dt": dt}},
        }
    )


class MaterialRangeTest(unittest.TestCase):
    def test_typical_material_has_no_issue(self) -> None:
        # steel-like conductivity, well inside the plausible band
        report = sanity_check(_single_material_dsl({"conductivity": 50.0}))

        self.assertNotIn("material_out_of_range", {i.code for i in report.issues})

    def test_conductivity_unit_error_warns_without_autofix(self) -> None:
        # 50000 W/(m·K) is ~100x above any real solid → a unit slip
        report = sanity_check(_single_material_dsl({"conductivity": 50000.0}))

        issue = _by_code(report, "material_out_of_range")
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.field, "physics.material.conductivity")
        self.assertEqual(issue.value["property"], "conductivity")
        self.assertEqual(issue.value["direction"], "above")
        self.assertIsNone(issue.suggestion)  # R1 flags; it does not guess the correct value

    def test_mildly_high_conductivity_is_suggestion(self) -> None:
        # 1500 is 3x above 500 — outside the band but within 10x → don't disturb repair loop
        report = sanity_check(_single_material_dsl({"conductivity": 1500.0}))

        self.assertEqual(_by_code(report, "material_out_of_range").level, "suggestion")

    def test_below_range_conductivity_warns(self) -> None:
        # 0.0005 is 20x below the 0.01 floor → warning, flagged as below
        report = sanity_check(_single_material_dsl({"conductivity": 0.0005}))

        issue = _by_code(report, "material_out_of_range")
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.value["direction"], "below")

    def test_region_material_flags_with_region_path(self) -> None:
        report = sanity_check(_two_region_dsl(steel_conductivity=50000.0))

        issue = _by_code(report, "material_out_of_range")
        self.assertEqual(issue.field, "physics.regions.0.conductivity")
        self.assertIn("steel", issue.message)

    def test_transient_density_out_of_range_warns(self) -> None:
        # k, cp in range; density 5e6 kg/m^3 is ~200x too high
        report = sanity_check(
            _transient_material_dsl(
                {"conductivity": 50.0, "density": 5e6, "specific_heat": 500.0}
            )
        )

        flagged = {
            i.value["property"] for i in report.issues if i.code == "material_out_of_range"
        }
        self.assertEqual(flagged, {"density"})


class TransientTimeStepTest(unittest.TestCase):
    def test_well_resolved_transient_has_no_issue(self) -> None:
        # copper, dt=1s → Fo≈7.2 (<25), 100 steps → neither gauge trips
        report = sanity_check(_transient_time_dsl(dt=1.0, t_end=100.0))

        codes = {i.code for i in report.issues}
        self.assertNotIn("time_step_underresolved", codes)
        self.assertNotIn("time_steps_excessive", codes)

    def test_large_dt_warns_underresolved(self) -> None:
        # dt=50s → Fo≈362 (>200): transient smeared though backward_euler is stable
        report = sanity_check(_transient_time_dsl(dt=50.0, t_end=100.0))

        issue = _by_code(report, "time_step_underresolved")
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.field, "numerics.time.dt")
        self.assertGreater(issue.value["fourier_number"], 200.0)
        # unlike the material check, R2 proposes a concrete, smaller dt (target Fo → dt)
        self.assertEqual(issue.suggestion["field"], "numerics.time.dt")
        self.assertLess(issue.suggestion["value"], 50.0)

    def test_moderately_large_dt_is_suggestion(self) -> None:
        # dt=10s → Fo≈72 (25<Fo<200): coarse, but acceptable if only the steady limit matters
        report = sanity_check(_transient_time_dsl(dt=10.0, t_end=100.0))

        self.assertEqual(_by_code(report, "time_step_underresolved").level, "suggestion")

    def test_tiny_dt_warns_excessive_steps(self) -> None:
        # dt=1e-4s over t_end=100s → 1e6 steps: Fo≪1 (no accuracy issue), pure cost
        report = sanity_check(_transient_time_dsl(dt=1e-4, t_end=100.0))

        issue = _by_code(report, "time_steps_excessive")
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.value["n_steps"], 1_000_000)
        self.assertNotIn("time_step_underresolved", {i.code for i in report.issues})

    def test_suggested_dt_targets_fourier_number(self) -> None:
        # dt_target = Fo_target·h²/α = 10·(0.004)²/α_copper ≈ 1.38 s
        report = sanity_check(_transient_time_dsl(dt=50.0, t_end=100.0))

        issue = _by_code(report, "time_step_underresolved")
        alpha = 400.0 / (8960.0 * 385.0)
        expected = 10.0 * (0.004**2) / alpha
        self.assertAlmostEqual(issue.suggestion["value"], expected, places=6)

    def test_steady_problem_has_no_time_step_issue(self) -> None:
        # guard: even with a time block present, a steady problem is skipped
        report = sanity_check(
            _transient_time_dsl(dt=50.0, t_end=100.0, problem_type="steady_heat")
        )

        self.assertNotIn("time_step_underresolved", {i.code for i in report.issues})


def _moving_gaussian_dsl(
    *,
    dt: float,
    t_end: float = 4.0,
    velocity: list[float] | None = None,
    path: list[dict] | None = None,
    sigma: float = 0.005,
) -> HeatDSL:
    # steel plate, mesh fine enough (100x100 → 5 cells/sigma) that only the *moving*
    # check can trip — not the spatial gaussian or Fourier checks
    source: dict = {"type": "gaussian", "amplitude": 1e8, "sigma": sigma}
    if path is not None:
        source["path"] = path
    else:
        source["center"] = [0.01, 0.05]
        if velocity is not None:
            source["velocity"] = velocity
    return HeatDSL.from_dict(
        {
            "problem": {"type": "transient_heat"},
            "domain": {
                "dim": 2,
                "shape": "rectangle",
                "size": [0.1, 0.1],
                "mesh": {"element": "quad", "resolution": [100, 100]},
            },
            "physics": {
                "material": {"conductivity": 50.0, "density": 7850.0, "specific_heat": 490.0},
                "source": source,
                "initial_temperature": 20.0,
            },
            "numerics": {"solver": {}, "time": {"t_end": t_end, "dt": dt}},
        }
    )


class MovingSourceStepTest(unittest.TestCase):
    def test_fine_step_has_no_issue(self) -> None:
        # v=0.02 m/s, dt=0.1s → 0.002 m/step = 0.4σ → smooth, no issue
        report = sanity_check(_moving_gaussian_dsl(dt=0.1, velocity=[0.02, 0.0]))

        self.assertNotIn("moving_source_understepped", {i.code for i in report.issues})

    def test_fast_source_big_step_warns(self) -> None:
        # v=0.02 m/s, dt=1s → 0.02 m/step = 4σ (>3): trail beads/aliases
        report = sanity_check(_moving_gaussian_dsl(dt=1.0, velocity=[0.02, 0.0]))

        issue = _by_code(report, "moving_source_understepped")
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.field, "numerics.time.dt")
        self.assertGreater(issue.value["ratio_sigma"], 3.0)
        self.assertLess(issue.suggestion["value"], 1.0)  # proposes a smaller dt

    def test_moderate_step_is_suggestion(self) -> None:
        # dt=0.5s → 0.01 m/step = 2σ (1<ratio<=3) → suggestion
        report = sanity_check(_moving_gaussian_dsl(dt=0.5, velocity=[0.02, 0.0]))

        self.assertEqual(_by_code(report, "moving_source_understepped").level, "suggestion")

    def test_static_gaussian_has_no_issue(self) -> None:
        # a fixed hotspot (no velocity) has nothing to resolve in time
        report = sanity_check(_moving_gaussian_dsl(dt=1.0, velocity=None))

        self.assertNotIn("moving_source_understepped", {i.code for i in report.issues})

    def test_path_uses_fastest_segment(self) -> None:
        # path 0.08 m over 2 s → 0.04 m/s; dt=0.5s → 0.02 m/step = 4σ → warning
        report = sanity_check(
            _moving_gaussian_dsl(
                dt=0.5,
                t_end=2.0,
                path=[{"t": 0.0, "point": [0.01, 0.05]}, {"t": 2.0, "point": [0.09, 0.05]}],
            )
        )

        issue = _by_code(report, "moving_source_understepped")
        self.assertEqual(issue.level, "warning")
        self.assertAlmostEqual(issue.value["speed"], 0.04, places=6)

    def test_suggested_dt_targets_half_sigma_per_step(self) -> None:
        # dt_target = 0.5σ / speed = 0.5*0.005/0.02 = 0.125 s
        report = sanity_check(_moving_gaussian_dsl(dt=1.0, velocity=[0.02, 0.0]))

        issue = _by_code(report, "moving_source_understepped")
        self.assertAlmostEqual(issue.suggestion["value"], 0.5 * 0.005 / 0.02, places=6)


def _inclusion_dsl(*, resolution: list[int], box: list[float]) -> HeatDSL:
    # a single small inclusion 'chip' inside a box-less 'matrix' background (gmsh)
    return HeatDSL.from_dict(
        {
            "problem": {"type": "steady_heat"},
            "domain": {
                "dim": 2,
                "shape": "rectangle",
                "size": [0.1, 0.1],
                "mesh": {
                    "element": "quad",
                    "resolution": resolution,
                    "backend": "gmsh",
                    "geometry": "generate",
                },
            },
            "physics": {
                "regions": [
                    {"name": "matrix", "conductivity": 1.0},
                    {"name": "chip", "box": box, "conductivity": 400.0},
                ],
                "boundary": {
                    "left": {"type": "dirichlet", "temperature": 100.0},
                    "right": {"type": "dirichlet", "temperature": 0.0},
                },
            },
            "numerics": {"solver": {}},
        }
    )


# a 0.01 m square inclusion centered in the 0.1 m domain
_CHIP_BOX = [0.045, 0.045, 0.055, 0.055]


class RegionResolutionTest(unittest.TestCase):
    def test_well_resolved_inclusion_has_no_issue(self) -> None:
        # res 40 → cell 0.0025 → 0.01/0.0025 = 4 cells across → ok
        report = sanity_check(_inclusion_dsl(resolution=[40, 40], box=_CHIP_BOX))

        self.assertNotIn("region_underresolved", {i.code for i in report.issues})

    def test_tiny_inclusion_warns(self) -> None:
        # res 10 → cell 0.01 → 0.01/0.01 = 1 cell across the 0.01 m chip → warning
        report = sanity_check(_inclusion_dsl(resolution=[10, 10], box=_CHIP_BOX))

        issue = _by_code(report, "region_underresolved")
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.field, "physics.regions.1.box")
        self.assertEqual(issue.value["region"], "chip")
        self.assertLess(issue.value["cells_across"], 2.0)
        # fix refines the mesh, on both axes
        self.assertEqual(issue.suggestion["field"], "domain.mesh.resolution")
        self.assertTrue(all(v > 10 for v in issue.suggestion["value"]))

    def test_moderately_resolved_inclusion_is_suggestion(self) -> None:
        # res 30 → cell 0.00333 → 0.01/0.00333 = 3 cells across (2<=c<4) → suggestion
        report = sanity_check(_inclusion_dsl(resolution=[30, 30], box=_CHIP_BOX))

        self.assertEqual(_by_code(report, "region_underresolved").level, "suggestion")

    def test_single_material_has_no_region_issue(self) -> None:
        report = sanity_check(_single_material_dsl({"conductivity": 50.0}))

        self.assertNotIn("region_underresolved", {i.code for i in report.issues})

    def test_tiled_large_regions_have_no_issue(self) -> None:
        # steel/copper half-domain blocks are large → many cells across → ok
        report = sanity_check(_two_region_dsl(steel_conductivity=16.0))

        self.assertNotIn("region_underresolved", {i.code for i in report.issues})

    def test_suggested_resolution_meets_target_cells(self) -> None:
        # target 4 cells across 0.01 m in a 0.1 m domain → ceil(0.1*4/0.01) = 40
        report = sanity_check(_inclusion_dsl(resolution=[10, 10], box=_CHIP_BOX))

        suggested = _by_code(report, "region_underresolved").suggestion["value"]
        self.assertEqual(suggested, [40, 40])


class SanityCheckTest(unittest.TestCase):
    def test_balanced_mesh_has_no_anisotropy_issue(self) -> None:
        report = sanity_check(_steady_dsl(resolution=[20, 20]))

        self.assertNotIn("mesh_anisotropy_high", {issue.code for issue in report.issues})

    def test_anisotropic_mesh_suggests_resolution_increase(self) -> None:
        report = sanity_check(_steady_dsl(resolution=[100, 5]))

        issues = {issue.code: issue for issue in report.issues}
        issue = issues["mesh_anisotropy_high"]
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.field, "domain.mesh.resolution")
        self.assertEqual(issue.suggestion["field"], "domain.mesh.resolution")
        self.assertEqual(issue.suggestion["value"], [100, 20])
        self.assertEqual(issue.value["coarsest_axes"], ["y"])
        self.assertEqual(issue.value["finest_axes"], ["x"])

    def test_anisotropic_mesh_warns_about_weak_solver_setup(self) -> None:
        report = sanity_check(
            _steady_dsl(
                resolution=[100, 5],
                solver={
                    "type": "cg",
                    "preconditioner": "none",
                    "tol": 1e-8,
                    "max_iter": 20,
                },
            )
        )

        issues = {issue.code: issue for issue in report.issues}
        issue = issues["anisotropic_mesh_solver_risk"]
        self.assertEqual(issue.level, "warning")
        self.assertEqual(issue.field, "numerics.solver")
        self.assertEqual(issue.suggestion["field"], "numerics.solver")
        self.assertEqual(issue.suggestion["value"]["type"], "cg")
        self.assertEqual(issue.suggestion["value"]["preconditioner"], "jacobi")
        self.assertEqual(issue.suggestion["value"]["max_iter"], 1000)


if __name__ == "__main__":
    unittest.main()
