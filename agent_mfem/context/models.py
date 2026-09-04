"""Serializable contracts for task-scoped Agent-MFEM context.

This module intentionally contains data models only. Persistence, prompt view
construction, and Flow integration belong to later layers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)


ContextStage = Literal[
    "parse",
    "sanity_check",
    "sanity_repair",
    "sanity_confirm",
    "run",
    "phys_check",
    "diagnose",
    "repair",
    "confirm",
    "revise",
    "done",
    "halt",
]
ContextStatus = Literal["created", "running", "done", "halt", "interrupted"]
ContextPriority = Literal["critical", "high", "medium", "low"]
ContextSource = Literal[
    "system",
    "project",
    "user",
    "default",
    "parser",
    "deterministic",
    "llm",
    "tool",
    "knowledge",
]
ContextEventKind = Literal[
    "task_created",
    "user_message",
    "stage_transition",
    "dsl_updated",
    "assumption_recorded",
    "sanity_recorded",
    "run_recorded",
    "physical_check_recorded",
    "diagnosis_recorded",
    "repair_proposed",
    "repair_decided",
    "knowledge_retrieved",
    "artifact_recorded",
    "context_compacted",
    "task_interrupted",
    "task_finished",
]
ArtifactKind = Literal[
    "dsl",
    "geo",
    "mesh",
    "cpp",
    "binary",
    "stdout",
    "stderr",
    "solution",
    "visualization",
    "log",
    "other",
]
EvidenceKind = Literal["sanity", "run", "physical", "diagnosis", "oracle"]
RepairTier = Literal["D", "H", "L", "U"]
RepairDecision = Literal["proposed", "accepted", "rejected", "failed"]
RevisionOperation = Literal["set", "remove"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a UTC offset")
    return value.astimezone(timezone.utc)


UtcDateTime = Annotated[datetime, AfterValidator(_normalize_utc)]


class _ContextModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ContextPolicy(_ContextModel):
    """Deterministic limits used later by a context-view builder."""

    max_context_tokens: int = Field(12_000, ge=1_000)
    max_knowledge_hits: int = Field(3, ge=0)
    max_log_tail_chars: int = Field(2_048, ge=0)
    max_geo_chars: int = Field(4_000, ge=0)


class TaskRevision(_ContextModel):
    """One user instruction applied after the original task intent."""

    revision: int = Field(..., ge=1)
    instruction: str = Field(..., min_length=1)
    event_id: str = Field(..., min_length=1)
    created_at: UtcDateTime = Field(default_factory=_utc_now)


class FieldProvenance(_ContextModel):
    """Origin and replacement chain for one normalized DSL field."""

    path: str = Field(..., min_length=1)
    source: ContextSource
    event_id: str = Field(..., min_length=1)
    revision: int = Field(0, ge=0)
    evidence_quote: str | None = None
    supersedes_event_id: str | None = None


class ArtifactRef(_ContextModel):
    """Task-relative reference to an artifact; the artifact is not embedded."""

    id: str = Field(..., min_length=1)
    kind: ArtifactKind
    path: str = Field(..., min_length=1)
    created_stage: ContextStage
    revision: int = Field(0, ge=0)
    created_at: UtcDateTime = Field(default_factory=_utc_now)
    sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    size_bytes: int | None = Field(None, ge=0)

    @field_validator("path")
    @classmethod
    def _task_relative_path(cls, value: str) -> str:
        posix = PurePosixPath(value)
        windows = PureWindowsPath(value)
        if posix.is_absolute() or windows.is_absolute():
            raise ValueError("artifact path must be relative to the task directory")
        if ".." in posix.parts or ".." in windows.parts:
            raise ValueError("artifact path must not escape the task directory")
        return value


class ContextEvent(_ContextModel):
    """One append-only event intended for a future events.jsonl store."""

    seq: int = Field(..., ge=1)
    event_id: str = Field(..., min_length=1)
    timestamp: UtcDateTime = Field(default_factory=_utc_now)
    kind: ContextEventKind
    stage: ContextStage
    revision: int = Field(0, ge=0)
    summary: str = Field(..., min_length=1)
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    artifact_ids: list[str] = Field(default_factory=list)


class EvidenceRecord(_ContextModel):
    """Structured evidence produced by checks, tools, diagnoses, or oracles."""

    id: str = Field(..., min_length=1)
    kind: EvidenceKind
    stage: ContextStage
    revision: int = Field(0, ge=0)
    summary: str = Field(..., min_length=1)
    data: dict[str, JsonValue] = Field(default_factory=dict)
    dsl_signature: str | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    created_at: UtcDateTime = Field(default_factory=_utc_now)


class DslChange(_ContextModel):
    """One guarded change to a normalized DSL document."""

    op: RevisionOperation
    path: str = Field(..., min_length=1)
    value: JsonValue | None = None
    evidence_quote: str | None = None

    @model_validator(mode="after")
    def _operation_matches_value(self) -> "DslChange":
        if self.op == "set" and self.value is None:
            raise ValueError("set change requires a non-null value")
        if self.op == "remove" and self.value is not None:
            raise ValueError("remove change must not carry a value")
        return self


class RepairAttempt(_ContextModel):
    """Auditable record of one D/H/L/U repair attempt."""

    attempt: int = Field(..., ge=1)
    revision: int = Field(0, ge=0)
    tier: RepairTier
    diagnosis_class: str = Field(..., min_length=1)
    suspect_fields: list[str] = Field(default_factory=list)
    changes: list[DslChange] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)
    decision: RepairDecision = "proposed"
    outcome: str | None = None
    before_dsl_signature: str = Field(..., min_length=1)
    after_dsl_signature: str | None = None
    created_at: UtcDateTime = Field(default_factory=_utc_now)


class RetrievalRecord(_ContextModel):
    """Trace of a knowledge retrieval request and its selected card IDs."""

    id: str = Field(..., min_length=1)
    revision: int = Field(0, ge=0)
    purpose: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    hit_ids: list[str] = Field(default_factory=list)
    consumed_by: ContextStage | None = None
    created_at: UtcDateTime = Field(default_factory=_utc_now)


class ContextBlock(_ContextModel):
    """One prioritized unit considered for a stage-specific prompt view."""

    name: str = Field(..., min_length=1)
    priority: ContextPriority
    content: str = ""
    estimated_tokens: int = Field(0, ge=0)
    source_event_ids: list[str] = Field(default_factory=list)
    included: bool = True
    omission_reason: str | None = None

    @model_validator(mode="after")
    def _omission_is_explained(self) -> "ContextBlock":
        if self.included and self.omission_reason is not None:
            raise ValueError("included block must not have an omission reason")
        if not self.included and not self.omission_reason:
            raise ValueError("omitted block requires an omission reason")
        return self


class ContextView(_ContextModel):
    """Budgeted context selected for one pipeline stage."""

    stage: ContextStage
    revision: int = Field(0, ge=0)
    blocks: list[ContextBlock] = Field(default_factory=list)
    estimated_tokens: int = Field(0, ge=0)
    token_budget: int = Field(12_000, ge=1)

    @model_validator(mode="after")
    def _validate_token_accounting(self) -> "ContextView":
        names = [block.name for block in self.blocks]
        if len(names) != len(set(names)):
            raise ValueError("context block names must be unique")
        expected = sum(block.estimated_tokens for block in self.blocks if block.included)
        if self.estimated_tokens != expected:
            raise ValueError("estimated_tokens must equal the sum of included blocks")
        if self.estimated_tokens > self.token_budget:
            raise ValueError("included context exceeds token_budget")
        return self

    @property
    def omitted_blocks(self) -> list[ContextBlock]:
        return [block for block in self.blocks if not block.included]


class SimulationContext(_ContextModel):
    """Compact snapshot for one simulation task.

    Full events are deliberately excluded; only the event cursor is retained so
    a future store can keep the snapshot bounded while appending events to JSONL.
    """

    schema_version: int = Field(1, ge=1)
    task_id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9._-]*$")
    created_at: UtcDateTime = Field(default_factory=_utc_now)
    updated_at: UtcDateTime = Field(default_factory=_utc_now)
    status: ContextStatus = "created"
    stage: ContextStage = "parse"
    revision: int = Field(0, ge=0)
    original_intent: str = Field(..., min_length=1)
    revisions: list[TaskRevision] = Field(default_factory=list)
    current_dsl: dict[str, JsonValue] | None = None
    dsl_signature: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    field_provenance: dict[str, FieldProvenance] = Field(default_factory=dict)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    repairs: list[RepairAttempt] = Field(default_factory=list)
    retrievals: list[RetrievalRecord] = Field(default_factory=list)
    artifacts: dict[str, ArtifactRef] = Field(default_factory=dict)
    event_count: int = Field(0, ge=0)
    last_event_id: str | None = None
    halt_reason: str | None = None
    resume_stage: ContextStage | None = None
    policy: ContextPolicy = Field(default_factory=ContextPolicy)

    @model_validator(mode="after")
    def _validate_snapshot_consistency(self) -> "SimulationContext":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")

        revision_numbers = [item.revision for item in self.revisions]
        if revision_numbers != list(range(1, self.revision + 1)):
            raise ValueError("revisions must contain each revision from 1 through revision")

        if (self.current_dsl is None) != (self.dsl_signature is None):
            raise ValueError("current_dsl and dsl_signature must be present together")

        if self.event_count == 0 and self.last_event_id is not None:
            raise ValueError("last_event_id requires at least one event")
        if self.event_count > 0 and self.last_event_id is None:
            raise ValueError("event_count requires last_event_id")

        for path, provenance in self.field_provenance.items():
            if path != provenance.path:
                raise ValueError("field_provenance key must equal its path")
        for artifact_id, artifact in self.artifacts.items():
            if artifact_id != artifact.id:
                raise ValueError("artifact index key must equal artifact.id")

        revisioned = [*self.evidence, *self.repairs, *self.retrievals]
        revisioned.extend(self.field_provenance.values())
        revisioned.extend(self.artifacts.values())
        if any(item.revision > self.revision for item in revisioned):
            raise ValueError("child record revision must not exceed context revision")

        if self.status == "created" and self.stage != "parse":
            raise ValueError("created context must be at parse stage")
        if self.status == "done" and self.stage != "done":
            raise ValueError("done context must be at done stage")
        if self.status == "halt":
            if self.stage != "halt" or not self.halt_reason:
                raise ValueError("halt context requires halt stage and halt_reason")
        if self.status == "interrupted" and self.resume_stage is None:
            raise ValueError("interrupted context requires resume_stage")
        return self
