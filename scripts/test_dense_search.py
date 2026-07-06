from __future__ import annotations
#pip install -e '.[rag]'
#python scripts/build_knowledge_index.py --dense
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_mfem.knowledge import (
    KnowledgeQuery,
    KnowledgeService,
    SentenceTransformerEmbeddingProvider,
    SQLiteKnowledgeStore,
)

embedder = SentenceTransformerEmbeddingProvider()
store = SQLiteKnowledgeStore(
    Path(".rag_store/knowledge.sqlite3")
)
service = KnowledgeService(store, embedder=embedder)

hits, trace = service.retrieve(
    KnowledgeQuery(
        text="CG 达到 max_iter 仍未收敛",
        stage="repair",
        purpose="failure",
        top_k=3,
    ),
    consumed_by="REPAIR",
)

context = service.format_context(hits)
print(context)