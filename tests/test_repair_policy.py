from __future__ import annotations

import json
import unittest
from pathlib import Path

from agent_mfem.agent.dsl_fixer import apply_patch
from agent_mfem.diagnose import _suspect
from agent_mfem.dsl.sanity import SanityIssue, SanityReport, sanity_check
from agent_mfem.dsl.schema import HeatDSL
from agent_mfem.repair import (
    autofix_schema,
    propose_ladder_patch,
    propose_sanity_patch,
    propose_schema_patch,
    schema_error_guidance,
    unresolved_sanity_issues,
)

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
_FAULTY = Path(__file__).resolve().parent.parent / "demo" / "faulty"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _issue(code: str, field: str, value, level: str = "warning") -> SanityIssue:
    return SanityIssue(
        level=level,
        code=code,
        field=field,
        message="",
        metric="",
        value=None,
        threshold="",
        suggestion={"field": field, "value": value, "reason": ""},
    )


# ---------------------------------------------------------------------------
# Tier D — L1 sanity
# ---------------------------------------------------------------------------


class SanityTierDTest(unittest.TestCase):
    def test_known_faulty_cases_get_the_documented_value(self):
        """The committed fault fixtures must resolve to their documented fixes."""
        expected = {
            "L1_time_step_error": ("numerics.time.dt", 1.37984),
            "L1_moving_source_step_error": ("numerics.time.dt", 0.125),
            "L1_region_resolution_error": ("domain.mesh.resolution", [40, 40]),
        }
        for name, (path, value) in expected.items():
            with self.subTest(name=name):
                dsl = HeatDSL.from_dict(_load(_FAULTY / f"{name}.json"))
                proposal = propose_sanity_patch(sanity_check(dsl))
                self.assertIsNotNone(proposal)
                self.assertEqual(proposal.tier, "D")
                changes = dict(proposal.changes)
                self.assertIn(path, changes)
                if isinstance(value, float):
                    self.assertAlmostEqual(changes[path], value, places=4)
                else:
                    self.assertEqual(changes[path], value)

    def test_material_unit_error_is_left_to_the_llm(self):
        """R1 withholds a value on purpose — tier D must not invent one."""
        dsl = HeatDSL.from_dict(_load(_FAULTY / "L1_material_unit_error.json"))
        report = sanity_check(dsl)
        self.assertIsNone(propose_sanity_patch(report))
        self.assertEqual(
            [i.code for i in unresolved_sanity_issues(report)], ["material_out_of_range"]
        )

    def test_suggestions_do_not_trigger_repair(self):
        report = SanityReport(
            issues=[_issue("x", "numerics.time.dt", 0.5, level="suggestion")]
        )
        self.assertIsNone(propose_sanity_patch(report))

    def test_clean_dsl_yields_no_patch(self):
        dsl = HeatDSL.from_dict(_load(_EXAMPLES / "steady_heat_2d.json"))
        self.assertIsNone(propose_sanity_patch(sanity_check(dsl)))


class ConflictMergeTest(unittest.TestCase):
    """Competing suggestions for one field must be reconciled, not last-write-wins."""

    def test_dt_takes_the_stricter_value(self):
        report = SanityReport(
            issues=[
                _issue("time_step_underresolved", "numerics.time.dt", 1.5),
                _issue("moving_source_understepped", "numerics.time.dt", 0.125),
            ]
        )
        proposal = propose_sanity_patch(report)
        self.assertEqual(dict(proposal.changes)["numerics.time.dt"], 0.125)

    def test_resolution_takes_the_per_axis_max(self):
        report = SanityReport(
            issues=[
                _issue("mesh_anisotropy_high", "domain.mesh.resolution", [60, 12]),
                _issue("gaussian_underresolved", "domain.mesh.resolution", [20, 63]),
                _issue("region_underresolved", "domain.mesh.resolution", [40, 40]),
            ]
        )
        proposal = propose_sanity_patch(report)
        self.assertEqual(
            dict(proposal.changes)["domain.mesh.resolution"], [60, 63]
        )

    def test_solver_merges_field_wise(self):
        report = SanityReport(
            issues=[
                _issue("a", "numerics.solver", {"preconditioner": "none", "max_iter": 5000}),
                _issue("b", "numerics.solver", {"preconditioner": "jacobi", "max_iter": 1000}),
            ]
        )
        merged = dict(propose_sanity_patch(report).changes)["numerics.solver"]
        self.assertEqual(merged["preconditioner"], "jacobi")
        self.assertEqual(merged["max_iter"], 5000)

    def test_irreconcilable_field_is_skipped(self):
        """No merge rule + genuine disagreement → leave that field to the LLM."""
        report = SanityReport(
            issues=[
                _issue("a", "physics.material.conductivity", 1.0),
                _issue("b", "physics.material.conductivity", 2.0),
            ]
        )
        self.assertIsNone(propose_sanity_patch(report))

    def test_real_multi_issue_dsl_merges_and_converges(self):
        """A degraded DSL firing four checks converges in one merged round."""
        raw = _load(_EXAMPLES / "gaussian_source_moving_2d.json")
        raw["numerics"]["time"]["dt"] = 0.5
        raw["domain"]["mesh"]["resolution"] = [60, 4]
        dsl = HeatDSL.from_dict(raw)
        self.assertGreaterEqual(len(sanity_check(dsl).issues), 3)

        proposal = propose_sanity_patch(sanity_check(dsl))
        patched, problems = apply_patch(
            dsl.normalized(), proposal.changes, [p for p, _ in proposal.changes]
        )
        self.assertEqual(problems, [])
        healed = HeatDSL.from_dict(patched)
        self.assertIsNone(propose_sanity_patch(sanity_check(healed)))


# ---------------------------------------------------------------------------
# Tier H — L2 runtime ladder
# ---------------------------------------------------------------------------


class LadderTest(unittest.TestCase):
    def _starved(self) -> HeatDSL:
        raw = _load(_EXAMPLES / "steady_heat_2d.json")
        raw["numerics"].setdefault("solver", {}).update(
            {"max_iter": 2, "preconditioner": "none", "type": "cg", "tol": 1e-10}
        )
        return HeatDSL.from_dict(raw)

    def test_starved_budget_jumps_to_a_workable_value(self):
        """max_iter=2 must reach a usable budget in one rung, not 2*5=10."""
        proposal = propose_ladder_patch("not_converged", self._starved(), {})
        self.assertEqual(proposal.tier, "H")
        self.assertEqual(proposal.changes, [("numerics.solver.max_iter", 1000)])

    def test_ladder_advances_and_then_defers_to_the_llm(self):
        dsl, consumed, steps = self._starved(), {}, []
        while (proposal := propose_ladder_patch("not_converged", dsl, consumed)) is not None:
            steps.append(proposal.ladder_step)
            patched, problems = apply_patch(
                dsl.normalized(), proposal.changes, _suspect("not_converged", dsl)
            )
            self.assertEqual(problems, [])
            dsl = HeatDSL.from_dict(patched)
        self.assertEqual(
            steps,
            [
                "raise_iteration_budget",
                "enable_jacobi",
                "switch_to_gmres",
                "loosen_tolerance",
            ],
        )

    def test_rung_state_persists_so_reentry_does_not_repeat(self):
        dsl, consumed = self._starved(), {}
        first = propose_ladder_patch("not_converged", dsl, consumed)
        patched, _ = apply_patch(
            dsl.normalized(), first.changes, _suspect("not_converged", dsl)
        )
        second = propose_ladder_patch(
            "not_converged", HeatDSL.from_dict(patched), consumed
        )
        self.assertNotEqual(first.ladder_step, second.ladder_step)

    def test_inapplicable_rung_is_skipped_not_wasted(self):
        """Jacobi already on → the timeout ladder must fall through to coarsening."""
        dsl = HeatDSL.from_dict(_load(_EXAMPLES / "steady_heat_2d.json"))
        self.assertEqual(dsl.numerics.solver.preconditioner, "jacobi")
        proposal = propose_ladder_patch("timeout", dsl, {})
        self.assertEqual(proposal.ladder_step, "coarsen_mesh")

    def test_classes_needing_physical_judgement_have_no_ladder(self):
        dsl = HeatDSL.from_dict(_load(_EXAMPLES / "steady_heat_2d.json"))
        for klass in ("nan", "out_of_bounds", "crash", "compile_error"):
            with self.subTest(klass=klass):
                self.assertIsNone(propose_ladder_patch(klass, dsl, {}))


# ---------------------------------------------------------------------------
# Tier D — L0 schema
# ---------------------------------------------------------------------------


class SchemaTierDTest(unittest.TestCase):
    def test_element_contradicting_dim_is_corrected(self):
        raw = _load(_EXAMPLES / "steady_heat_2d.json")
        raw["domain"]["mesh"]["element"] = "hex"
        self.assertEqual(
            propose_schema_patch(raw).changes, [("domain.mesh.element", "quad")]
        )
        self.assertIsNotNone(autofix_schema(raw))

    def test_origin_length_is_padded_to_dim(self):
        raw = _load(_EXAMPLES / "steady_heat_2d.json")
        raw["domain"]["origin"] = [0.0, 0.0, 0.0]
        self.assertEqual(
            dict(propose_schema_patch(raw).changes)["domain.origin"], [0.0, 0.0]
        )

    def test_moving_source_flips_problem_type(self):
        raw = _load(_EXAMPLES / "gaussian_source_moving_2d.json")
        raw["problem"]["type"] = "steady_heat"
        self.assertEqual(
            dict(propose_schema_patch(raw).changes)["problem.type"], "transient_heat"
        )
        self.assertIsNotNone(autofix_schema(raw))

    def test_ambiguous_dimension_is_refused(self):
        """dim and size disagree — which one is the typo is the user's call."""
        raw = _load(_EXAMPLES / "steady_heat_2d.json")
        raw["domain"]["size"] = [0.1, 0.1, 0.1]
        self.assertIsNone(propose_schema_patch(raw))

    def test_physical_quantities_are_never_invented(self):
        for mutate in (
            lambda r: r["physics"]["material"].update(conductivity=-5.0),
            lambda r: r["physics"].update(boundary={"left": {"type": "neumann", "flux": 0.0}}),
        ):
            with self.subTest(mutate=mutate):
                raw = _load(_EXAMPLES / "steady_heat_2d.json")
                mutate(raw)
                self.assertIsNone(autofix_schema(raw))

    def test_autofix_rejects_a_patch_that_does_not_actually_validate(self):
        """A fixable element plus an unfixable value must not be reported as fixed."""
        raw = _load(_EXAMPLES / "steady_heat_2d.json")
        raw["domain"]["mesh"]["element"] = "hex"
        raw["physics"]["material"]["conductivity"] = -1.0
        self.assertIsNotNone(propose_schema_patch(raw))  # element alone looks fixable
        self.assertIsNone(autofix_schema(raw))  # but the DSL still does not validate

    def test_guidance_is_actionable_and_optional(self):
        self.assertIn("dim", schema_error_guidance("dim=2 requires shape 'rectangle'"))
        self.assertEqual(schema_error_guidance("something entirely unrelated"), "")


if __name__ == "__main__":
    unittest.main()
