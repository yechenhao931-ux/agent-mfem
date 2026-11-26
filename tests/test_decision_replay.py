"""The two replay prompts must differ only in pre-decision history."""
import json
import unittest

from agent_mfem.agent.dsl_fixer import _describe
from scripts.replay_case111_decision import branch_models, decision_views, load_decision


class DecisionReplayTests(unittest.TestCase):
    def test_counterfactual_arms_change_only_prior_rows(self):
        fixture, base, intent, _ = load_decision()
        payloads, templates = {}, {}
        for arm, diag in decision_views(fixture).items():
            message = _describe(base, diag, intent)
            start = message.index('{"accuracy":')
            payload, length = json.JSONDecoder().raw_decode(message[start:])
            rows = payload.pop("history")
            payloads[arm] = rows
            templates[arm] = (payload, message[:start], message[start + length:])
            for row in rows:
                self.assertEqual(set(row) - {"proposal"},
                                 {"dsl", "dsl_signature", "ndofs", "num_elements", "zz",
                                  "accuracy", "run_seconds"})
                self.assertNotIn("reference_error", row)
        self.assertEqual(templates["current_only"], templates["with_history"])
        current, past = payloads["current_only"], payloads["with_history"]
        self.assertEqual(len(current), 1)
        self.assertEqual(current, past[-1:])
        self.assertEqual(len(past), 3)
        self.assertNotIn("proposal", current[0])
        self.assertEqual([r["dsl"]["numerics"]["fem"]["order"] for r in past], [1, 2, 3])
        self.assertEqual([r["proposal"]["changes"] for r in past[:-1]],
                         [[["numerics.fem.order", 2]], [["numerics.fem.order", 3]]])

    def test_candidate_solves_branch_from_same_p3(self):
        fixture, base, _, _ = load_decision()
        models = branch_models(base, fixture["candidates"])
        self.assertEqual([(d.numerics.fem.order, d.domain.mesh.refine) for d in models.values()],
                         [(3, 0), (4, 0), (3, 1)])
        self.assertTrue(all(d.physics == base.physics for d in models.values()))
