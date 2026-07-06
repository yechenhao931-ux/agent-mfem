#!/usr/bin/env python3
"""Build and smoke-query the local thermal knowledge index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_mfem.knowledge import (  # noqa: E402
    KnowledgeQuery,
    SentenceTransformerEmbeddingProvider,
    SQLiteKnowledgeStore,
    load_cards,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cards",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "cards",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=PROJECT_ROOT / ".rag_store" / "knowledge.sqlite3",
    )
    parser.add_argument("--index-version", default="2026-07-06-seed-v1")
    parser.add_argument(
        "--dense",
        action="store_true",
        help="also build BGE embeddings (requires: pip install -e '.[rag]')",
    )
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--query", help="optional smoke query after building")
    parser.add_argument(
        "--stage",
        choices=["parse", "sanity", "diagnose", "repair", "developer"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cards = load_cards(args.cards)
    embedder = (
        SentenceTransformerEmbeddingProvider(args.model)
        if args.dense
        else None
    )
    store = SQLiteKnowledgeStore(args.db)
    count = store.rebuild(
        cards,
        embedder=embedder,
        index_version=args.index_version,
    )
    mode = "hybrid" if embedder else "lexical"
    print(f"built {count} knowledge cards → {args.db} ({mode})")
    if args.query:
        hits = store.search(
            KnowledgeQuery(text=args.query, stage=args.stage),
            embedder=embedder,
        )
        for hit in hits:
            print(f"{hit.score:.6f}\t{hit.card.id}\t{hit.card.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
