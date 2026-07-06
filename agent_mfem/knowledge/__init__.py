"""Stage-aware thermal-simulation knowledge retrieval.

The state machine owns retrieval timing.  This package only provides the
deterministic card/index/query mechanisms; it does not let an LLM mutate DSL
state or decide when retrieval should run.
"""

from agent_mfem.knowledge.cards import load_cards
from agent_mfem.knowledge.embeddings import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from agent_mfem.knowledge.models import (
    KnowledgeCard,
    KnowledgeQuery,
    RetrievalHit,
    RetrievalTrace,
    SourceRef,
)
from agent_mfem.knowledge.service import KnowledgeService
from agent_mfem.knowledge.store import SQLiteKnowledgeStore

__all__ = [
    "EmbeddingProvider",
    "KnowledgeCard",
    "KnowledgeQuery",
    "KnowledgeService",
    "RetrievalHit",
    "RetrievalTrace",
    "SQLiteKnowledgeStore",
    "SentenceTransformerEmbeddingProvider",
    "SourceRef",
    "load_cards",
]
