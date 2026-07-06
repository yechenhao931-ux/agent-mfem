#!/usr/bin/env python3
"""Evaluate Recall@K and MRR on labelled stage-aware retrieval queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_mfem.knowledge import (  # noqa: E402
    KnowledgeQuery,
    SentenceTransformerEmbeddingProvider,
    SQLiteKnowledgeStore,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        type=Path,
        default=PROJECT_ROOT / ".rag_store" / "knowledge.sqlite3",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "eval" / "seed_queries.json",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = json.loads(args.queries.read_text(encoding="utf-8"))
    store = SQLiteKnowledgeStore(args.db)
    embedder = SentenceTransformerEmbeddingProvider(args.model) if args.dense else None
    recalled = 0
    reciprocal_rank = 0.0

    for case in cases:
        hits = store.search(
            KnowledgeQuery(
                text=case["query"],
                stage=case.get("stage"),
                top_k=args.top_k,
                purpose="offline_eval",
            ),
            embedder=embedder,
        )
        relevant = set(case["relevant_card_ids"])
        ids = [hit.card.id for hit in hits]
        first_rank = next((rank for rank, card_id in enumerate(ids, 1) if card_id in relevant), None)
        if first_rank is not None:
            recalled += 1
            reciprocal_rank += 1.0 / first_rank
        print(
            f"{case['id']}: rank={first_rank or '-'} "
            f"target={sorted(relevant)} hits={ids}"
        )

    total = len(cases)
    recall = recalled / total if total else 0.0
    mrr = reciprocal_rank / total if total else 0.0
    print(f"Recall@{args.top_k}={recall:.4f}  MRR={mrr:.4f}  queries={total}")
    return 0 if recalled == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
