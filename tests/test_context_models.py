from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from agent_mfem.context import (
    ArtifactRef,
    ContextBlock,
    ContextEvent,
    ContextPolicy,
    ContextView,
    DslChange,
    EvidenceRecord,
    FieldProvenance,
    RepairAttempt,
    RetrievalRecord,
    SimulationContext,
    TaskRevision,
)


class ContextModelTest(unittest.TestCase):
    def test_minimal_context_has_safe_defaults(self) -> None:
        context = SimulationContext(task_id="case-001", original_intent="求解二维稳态导热")

        self.assertEqual(context.schema_version, 1)
        self.assertEqual(context.status, "created")
        self.assertEqual(context.stage, "parse")
        self.assertEqual(context.revision, 0)
        self.assertEqual(context.policy.max_context_tokens, 12_000)
        self.assertEqual(context.policy.max_knowledge_hits, 3)
        self.assertEqual(context.event_count, 0)
        self.assertNotIn("events", type(context).model_fields)

    def test_core_models_round_trip_as_json(self) -> None:
        models = [
            ContextPolicy(),
            TaskRevision(revision=1, instruction="网格加密一倍", event_id="evt-2"),
            FieldProvenance(
                path="domain.mesh.resolution",
                source="user",
                event_id="evt-2",
                revision=1,
                evidence_quote="网格加密一倍",
            ),
            ArtifactRef(
                id="cpp-1",
                kind="cpp",
                path="artifacts/probe.cpp",
                created_stage="run",
                revision=1,
                size_bytes=128,
            ),
            ContextEvent(
                seq=2,
                event_id="evt-2",
                kind="user_message",
                stage="revise",
                revision=1,
                summary="用户要求网格加密",
                payload={"factor": 2},
            ),
            EvidenceRecord(
                id="evidence-1",
                kind="run",
                stage="run",
                revision=1,
                summary="求解器收敛",
                data={"iterations": 12, "converged": True},
            ),
            DslChange(op="set", path="domain.mesh.resolution", value=[64, 64]),
            RepairAttempt(
                attempt=1,
                revision=1,
                tier="D",
                diagnosis_class="sanity_resolution",
                changes=[
                    DslChange(op="set", path="domain.mesh.resolution", value=[64, 64])
                ],
                rationale="采用检查器给出的确定性修正",
                decision="accepted",
                before_dsl_signature="before",
                after_dsl_signature="after",
            ),
            RetrievalRecord(
                id="retrieval-1",
                revision=1,
                purpose="failure_recovery",
                query="not_converged max_iter",
                filters={"kind": "failure_recovery"},
                hit_ids=["failure.solver.not_converged"],
                consumed_by="repair",
            ),
            ContextBlock(
                name="current_dsl",
                priority="critical",
                content='{"problem":{"type":"steady_heat"}}',
                estimated_tokens=10,
                source_event_ids=["evt-1"],
            ),
            ContextView(
                stage="repair",
                revision=1,
                blocks=[
                    ContextBlock(
                        name="current_dsl",
                        priority="critical",
                        content="dsl",
                        estimated_tokens=10,
                    )
                ],
                estimated_tokens=10,
            ),
        ]

        for model in models:
            with self.subTest(model=type(model).__name__):
                restored = type(model).model_validate_json(model.model_dump_json())
                self.assertEqual(restored, model)

    def test_context_snapshot_round_trip(self) -> None:
        context = SimulationContext(
            task_id="case-001",
            original_intent="求解二维稳态导热",
            status="running",
            stage="revise",
            revision=1,
            revisions=[TaskRevision(revision=1, instruction="网格加密", event_id="evt-2")],
            current_dsl={"domain": {"mesh": {"resolution": [64, 64]}}},
            dsl_signature="dsl-v2",
            field_provenance={
                "domain.mesh.resolution": FieldProvenance(
                    path="domain.mesh.resolution",
                    source="user",
                    event_id="evt-2",
                    revision=1,
                )
            },
            artifacts={
                "dsl-1": ArtifactRef(
                    id="dsl-1",
                    kind="dsl",
                    path="artifacts/current.json",
                    created_stage="revise",
                    revision=1,
                )
            },
            event_count=2,
            last_event_id="evt-2",
        )

        restored = SimulationContext.model_validate_json(context.model_dump_json())
        self.assertEqual(restored, context)

    def test_unknown_fields_are_forbidden(self) -> None:
        with self.assertRaises(ValidationError):
            ContextPolicy(unexpected=True)

    def test_task_id_is_portable(self) -> None:
        for task_id in ["UpperCase", "contains space", "../case"]:
            with self.subTest(task_id=task_id), self.assertRaises(ValidationError):
                SimulationContext(task_id=task_id, original_intent="test")

    def test_artifact_path_must_stay_inside_task_directory(self) -> None:
        for path in ["/tmp/probe.cpp", "../probe.cpp", "artifacts/../../probe.cpp", "C:\\tmp\\probe.cpp"]:
            with self.subTest(path=path), self.assertRaises(ValidationError):
                ArtifactRef(id="cpp-1", kind="cpp", path=path, created_stage="run")

        artifact = ArtifactRef(
            id="cpp-1", kind="cpp", path="artifacts/probe.cpp", created_stage="run"
        )
        self.assertEqual(artifact.path, "artifacts/probe.cpp")

    def test_dsl_change_operation_controls_value(self) -> None:
        self.assertEqual(DslChange(op="remove", path="numerics.time").op, "remove")

        with self.assertRaises(ValidationError):
            DslChange(op="set", path="numerics.time")
        with self.assertRaises(ValidationError):
            DslChange(op="remove", path="numerics.time", value={"dt": 0.1})

    def test_snapshot_revisions_times_and_indexes_are_consistent(self) -> None:
        with self.assertRaises(ValidationError):
            SimulationContext(
                task_id="case-1",
                original_intent="test",
                revision=2,
                revisions=[TaskRevision(revision=2, instruction="change", event_id="evt-2")],
            )

        with self.assertRaises(ValidationError):
            SimulationContext(
                task_id="case-1",
                original_intent="test",
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc) - timedelta(days=1),
            )

        provenance = FieldProvenance(
            path="physics.material.conductivity", source="user", event_id="evt-1"
        )
        with self.assertRaises(ValidationError):
            SimulationContext(
                task_id="case-1",
                original_intent="test",
                field_provenance={"wrong.path": provenance},
            )

        artifact = ArtifactRef(
            id="cpp-1", kind="cpp", path="artifacts/probe.cpp", created_stage="run"
        )
        with self.assertRaises(ValidationError):
            SimulationContext(
                task_id="case-1",
                original_intent="test",
                artifacts={"wrong-id": artifact},
            )

    def test_timestamps_require_timezone_and_are_normalized_to_utc(self) -> None:
        with self.assertRaises(ValidationError):
            ContextEvent(
                seq=1,
                event_id="evt-1",
                timestamp=datetime(2026, 1, 1),
                kind="task_created",
                stage="parse",
                summary="created",
            )

        event = ContextEvent(
            seq=1,
            event_id="evt-1",
            timestamp=datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=8))),
            kind="task_created",
            stage="parse",
            summary="created",
        )
        self.assertEqual(event.timestamp.utcoffset(), timedelta(0))

    def test_view_tracks_tokens_and_omitted_blocks(self) -> None:
        view = ContextView(
            stage="diagnose",
            blocks=[
                ContextBlock(
                    name="failure",
                    priority="critical",
                    content="not converged",
                    estimated_tokens=20,
                ),
                ContextBlock(
                    name="old_logs",
                    priority="low",
                    estimated_tokens=100,
                    included=False,
                    omission_reason="budget",
                ),
            ],
            estimated_tokens=20,
            token_budget=20,
        )

        self.assertEqual([block.name for block in view.omitted_blocks], ["old_logs"])

        with self.assertRaises(ValidationError):
            ContextView(
                stage="diagnose",
                blocks=[
                    ContextBlock(
                        name="failure",
                        priority="critical",
                        estimated_tokens=20,
                    )
                ],
                estimated_tokens=19,
            )

    def test_oracle_evidence_is_supported(self) -> None:
        evidence = EvidenceRecord(
            id="oracle-1",
            kind="oracle",
            stage="phys_check",
            summary="与解析解对比通过",
            data={"max_relative_error": 0.012},
        )

        self.assertEqual(evidence.kind, "oracle")


if __name__ == "__main__":
    unittest.main()
