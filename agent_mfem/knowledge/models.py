"""Structured contracts shared by ingestion, retrieval, Flow and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


KnowledgeStage = Literal["parse", "sanity", "diagnose", "repair", "developer"]
KnowledgeKind = Literal[
    "problem_template",
    "material_property",
    "boundary_pattern",
    "solver_guide",
    "mesh_time_rule",
    "failure_recovery",
    "capability",
]


class SourceRef(BaseModel):
    """Traceable origin for one curated knowledge card."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1)
    locator: str = Field(..., min_length=1, description="Repository path or canonical URL")
    section: str | None = None
    version: str | None = None


class KnowledgeCard(BaseModel):
    """One semantic unit; cards are curated instead of fixed-token chunks."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9._-]*$")
    kind: KnowledgeKind
    title: str = Field(..., min_length=1)
    stages: list[KnowledgeStage] = Field(..., min_length=1)
    applicability: dict[str, Any] = Field(default_factory=dict)
    content: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    dsl_fields: list[str] = Field(default_factory=list)
    guidance: list[str] = Field(default_factory=list)
    contraindications: list[str] = Field(default_factory=list)
    verification: list[str] = Field(default_factory=list)
    source: SourceRef

    @field_validator("stages", "tags", "dsl_fields")
    @classmethod
    def _unique_items(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))

    def searchable_text(self) -> str:
        """Stable text used by both lexical and dense indexes."""
        applicability = " ".join(
            f"{key}={_flatten(value)}" for key, value in sorted(self.applicability.items())
        )
        parts = [
            self.title,
            self.kind,
            " ".join(self.stages),
            applicability,
            self.content,
            " ".join(self.tags),
            " ".join(self.dsl_fields),
            " ".join(self.guidance),
            " ".join(self.contraindications),
            " ".join(self.verification),
        ]
        return "\n".join(part for part in parts if part)


class KnowledgeQuery(BaseModel):
    """A stage-owned retrieval request."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)
    stage: KnowledgeStage | None = None
    kind: KnowledgeKind | None = None
    top_k: int = Field(6, ge=1, le=50)
    purpose: str = "unspecified"
    filters: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(BaseModel):
    card: KnowledgeCard
    score: float
    lexical_score: float | None = None
    dense_score: float | None = None


class RetrievalTrace(BaseModel):
    purpose: str
    query: str
    filters: dict[str, Any] = Field(default_factory=dict)
    hits: list[dict[str, Any]] = Field(default_factory=list)
    index_version: str
    latency_ms: float
    consumed_by: str | None = None


def _flatten(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(f"{k}:{_flatten(v)}" for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple, set)):
        return " ".join(_flatten(item) for item in value)
    return str(value)
