from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from agent_mfem.knowledge import (
    KnowledgeQuery,
    KnowledgeService,
    SQLiteKnowledgeStore,
    load_cards,
)


ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "knowledge_base" / "cards"
EVAL = ROOT / "knowledge_base" / "eval" / "seed_queries.json"


class _FakeEmbedder:
    model_name = "test-semantic-embedder"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    @staticmethod
    def _one(text: str) -> list[float]:
        groups = [
            ("not_converged", "不收敛", "迭代失败", "max_iter"),
            ("gaussian", "高斯", "sigma", "热点抹平"),
            ("compile", "编译", "render_bug", "category_c"),
            ("绝热", "neumann", "奇异", "适定性"),
        ]
        values = [float(any(term in text.lower() for term in group)) for group in groups]
        return values if any(values) else [0.5, 0.5, 0.5, 0.5]


class KnowledgeRetrievalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cards = load_cards(CARDS)
        self.db = Path(self.tmp.name) / "knowledge.sqlite3"

    def test_seed_cards_are_valid_and_unique(self) -> None:
        self.assertGreaterEqual(len(self.cards), 5)
        self.assertEqual(len(self.cards), len({card.id for card in self.cards}))

    def test_lexical_seed_queries_recall_at_3(self) -> None:
        store = SQLiteKnowledgeStore(self.db)
        store.rebuild(self.cards, index_version="test-lexical")
        queries = json.loads(EVAL.read_text(encoding="utf-8"))
        for item in queries:
            with self.subTest(query=item["id"]):
                hits = store.search(
                    KnowledgeQuery(
                        text=item["query"],
                        stage=item["stage"],
                        top_k=3,
                    )
                )
                ids = {hit.card.id for hit in hits}
                self.assertTrue(set(item["relevant_card_ids"]) & ids, ids)

    def test_dense_retrieval_and_context_keep_sources(self) -> None:
        embedder = _FakeEmbedder()
        store = SQLiteKnowledgeStore(self.db)
        store.rebuild(
            self.cards,
            embedder=embedder,
            index_version="test-hybrid",
        )
        service = KnowledgeService(store, embedder=embedder)
        hits, trace = service.retrieve(
            KnowledgeQuery(
                text="迭代失败但输入物理参数没有异常",
                stage="repair",
                purpose="failure",
                top_k=2,
            ),
            consumed_by="REPAIR",
        )
        self.assertEqual(hits[0].card.id, "failure.solver.not_converged")
        context = service.format_context(hits)
        self.assertIn("[KB:failure.solver.not_converged]", context)
        self.assertIn("来源:", context)
        self.assertEqual(trace.index_version, "test-hybrid")
        self.assertEqual(trace.consumed_by, "REPAIR")

    def test_applicability_filter_excludes_conflicting_card(self) -> None:
        store = SQLiteKnowledgeStore(self.db)
        store.rebuild(self.cards, index_version="test-filter")
        hits = store.search(
            KnowledgeQuery(
                text="not_converged max_iter",
                stage="repair",
                filters={"error_class": "out_of_bounds"},
            )
        )
        self.assertNotIn("failure.solver.not_converged", {hit.card.id for hit in hits})


if __name__ == "__main__":
    unittest.main()
