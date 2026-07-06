"""Retrieval façade and prompt-context assembly."""

from __future__ import annotations

from time import perf_counter

from agent_mfem.knowledge.embeddings import EmbeddingProvider
from agent_mfem.knowledge.models import KnowledgeQuery, RetrievalHit, RetrievalTrace
from agent_mfem.knowledge.store import SQLiteKnowledgeStore


class KnowledgeService:
    def __init__(
        self,
        store: SQLiteKnowledgeStore,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(
        self,
        query: KnowledgeQuery,
        *,
        consumed_by: str | None = None,
    ) -> tuple[list[RetrievalHit], RetrievalTrace]:
        started = perf_counter()
        hits = self.store.search(query, embedder=self.embedder)
        trace = RetrievalTrace(
            purpose=query.purpose,
            query=query.text,
            filters={"stage": query.stage, "kind": query.kind, **query.filters},
            hits=[
                {
                    "card_id": hit.card.id,
                    "score": hit.score,
                    "source": hit.card.source.locator,
                }
                for hit in hits
            ],
            index_version=self.store.index_version(),
            latency_ms=(perf_counter() - started) * 1000,
            consumed_by=consumed_by,
        )
        return hits, trace

    @staticmethod
    def format_context(hits: list[RetrievalHit], *, max_chars: int = 6000) -> str:
        blocks: list[str] = []
        used = 0
        for hit in hits:
            card = hit.card
            source = card.source.locator
            if card.source.section:
                source += f"#{card.source.section}"
            if card.source.version:
                source += f" (version={card.source.version})"
            lines = [
                f"[KB:{card.id}] {card.title}",
                card.content,
            ]
            if card.guidance:
                lines.append("建议: " + "；".join(card.guidance))
            if card.contraindications:
                lines.append("禁忌: " + "；".join(card.contraindications))
            if card.verification:
                lines.append("验证: " + "；".join(card.verification))
            lines.append(f"来源: {card.source.title} — {source}")
            block = "\n".join(lines)
            if blocks and used + len(block) > max_chars:
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)
