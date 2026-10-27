"""Regressions from the real case115 comparison: actionable bounded retries."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_mfem.llm.messages import assistant, ToolCall
from agent_mfem.result_review import ReviewDecision, ReviewPolicy, apply_solver_decision, run_result_review
from tests.test_review_recovery import case115, report


def proposal(**changes):
    return {"action": "repair_solver", "reason": "test proposal", "evidence_ids": ["E_residual"],
            "expected_effect": "lower residual", "solver": {"max_iter": 5000}, **changes}


class SequenceLLM:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.payloads = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    async def invoke(self, messages):
        self.payloads.append(json.loads(messages[-1].content))
        return assistant(tool_calls=[ToolCall("test", "submit_result_review", next(self.actions))])


class ReviewProtocolTests(unittest.IsolatedAsyncioTestCase):
    def test_solver_mesh_conflict_identifies_field_and_correction(self):
        with self.assertRaisesRegex(ValueError, "mesh_resolution.*repair_mesh"):
            apply_solver_decision(case115(), ReviewDecision(**proposal(mesh_resolution=[400, 8])), ReviewPolicy())

    async def test_bad_evidence_or_mesh_field_can_be_corrected_without_resolving(self):
        accept = {"action": "accept", "reason": "verified", "expected_effect": "finish", "evidence_ids": ["E_residual"]}
        for bad, error_fragment in ((proposal(evidence_ids=["E_solver", "history:round0"]), "history:round0"),
                                    (proposal(mesh_resolution=[400, 8]), "mesh_resolution")):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp, \
                    patch("agent_mfem.result_review.probe_dsl", side_effect=[report(), report(1e-10)]) as run:
                llm = SequenceLLM([bad, proposal(), accept])
                result = await run_result_review(case115(), Path(tmp)/"r", llm=llm)
            self.assertEqual(result["status"], "accepted")
            self.assertEqual((result["repairs"], result["review_calls"], run.call_count), (1, 3, 2))
            rejected = llm.payloads[1]["evidence"]["E_proposal_rejected"]
            self.assertIn(error_fragment, rejected["error"])
            self.assertIn("E_attempt", llm.payloads[1]["allowed_evidence_ids"])
            self.assertNotIn("history:round0", llm.payloads[1]["allowed_evidence_ids"])
            self.assertEqual(llm.payloads[1]["dsl"]["numerics"]["solver"]["max_iter"], 1000)
            self.assertEqual(llm.payloads[1]["history"][-1]["kind"], "proposal_rejected")

    async def test_repeated_bad_evidence_exhausts_review_budget_without_patching(self):
        llm = SequenceLLM([proposal(evidence_ids=["history:round0"])] * 2)
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report()) as run:
            result = await run_result_review(case115(), Path(tmp)/"r", llm=llm, policy=ReviewPolicy(max_review_calls=2))
        self.assertEqual(result["reason"], "review_call_budget_exhausted")
        self.assertEqual(result["review_calls"], 2)
        self.assertEqual(result["repairs"], 0)
        self.assertEqual(run.call_count, 1)
        self.assertTrue(all(d["status"] == "proposal_rejected" for d in result["decisions"]))

    async def test_accept_with_patch_fields_requires_explicit_correction(self):
        llm = SequenceLLM([proposal(action="accept"), proposal(action="accept", solver=None)])
        with tempfile.TemporaryDirectory() as tmp, patch("agent_mfem.result_review.probe_dsl", return_value=report(1e-10)) as run:
            result = await run_result_review(case115(), Path(tmp)/"r", llm=llm)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual((result["review_calls"], result["repairs"], run.call_count), (2, 0, 1))
        self.assertIn("omit both or set null", llm.payloads[1]["evidence"]["E_proposal_rejected"]["error"])
