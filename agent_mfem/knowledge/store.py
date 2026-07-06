"""Small-corpus hybrid retrieval: SQLite FTS5/BM25 + exact dense cosine + RRF."""

from __future__ import annotations

import math
import re
import sqlite3
import struct
from pathlib import Path
from typing import Iterable

from agent_mfem.knowledge.embeddings import EmbeddingProvider
from agent_mfem.knowledge.models import KnowledgeCard, KnowledgeQuery, RetrievalHit


_RUN = re.compile(r"[0-9A-Za-z_./:+-]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_CJK = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]+$")
_RRF_K = 60


class SQLiteKnowledgeStore:
    """Rebuildable local index; optimized for thousands, not millions, of cards."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def rebuild(
        self,
        cards: Iterable[KnowledgeCard],
        *,
        embedder: EmbeddingProvider | None = None,
        index_version: str = "dev",
    ) -> int:
        cards = list(cards)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        try:
            self._create_schema(conn)
            vectors = (
                embedder.embed_documents([card.searchable_text() for card in cards])
                if embedder
                else [None] * len(cards)
            )
            if len(vectors) != len(cards):
                raise ValueError("embedding provider returned a different number of vectors")
            with conn:
                conn.execute("DELETE FROM card_stages")
                conn.execute("DELETE FROM cards")
                conn.execute("DELETE FROM cards_fts")
                conn.execute("DELETE FROM metadata")
                for card, vector in zip(cards, vectors):
                    normalized = _normalize(vector) if vector is not None else None
                    conn.execute(
                        """
                        INSERT INTO cards(id, kind, payload_json, search_text, embedding, embedding_dim)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            card.id,
                            card.kind,
                            card.model_dump_json(),
                            card.searchable_text(),
                            _pack(normalized) if normalized is not None else None,
                            len(normalized) if normalized is not None else None,
                        ),
                    )
                    conn.executemany(
                        "INSERT INTO card_stages(card_id, stage) VALUES (?, ?)",
                        [(card.id, stage) for stage in card.stages],
                    )
                    conn.execute(
                        "INSERT INTO cards_fts(id, title, body) VALUES (?, ?, ?)",
                        (card.id, card.title, card.searchable_text()),
                    )
                conn.executemany(
                    "INSERT INTO metadata(key, value) VALUES (?, ?)",
                    [
                        ("index_version", index_version),
                        ("embedding_model", embedder.model_name if embedder else ""),
                    ],
                )
            return len(cards)
        finally:
            conn.close()

    def search(
        self,
        query: KnowledgeQuery,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> list[RetrievalHit]:
        if not self.path.exists():
            raise FileNotFoundError(f"knowledge index does not exist: {self.path}")
        conn = sqlite3.connect(self.path)
        try:
            if embedder:
                stored_model = self._metadata(conn, "embedding_model")
                if not stored_model:
                    raise ValueError("index has no dense vectors; rebuild it with --dense")
                if stored_model != embedder.model_name:
                    raise ValueError(
                        f"query embedding model {embedder.model_name!r} does not match "
                        f"index model {stored_model!r}"
                    )
            lexical = self._lexical(conn, query, limit=max(query.top_k * 8, 100))
            dense = self._dense(conn, query, embedder) if embedder else []
            return self._fuse(lexical, dense, query.top_k)
        finally:
            conn.close()

    def index_version(self) -> str:
        if not self.path.exists():
            return "missing"
        conn = sqlite3.connect(self.path)
        try:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'index_version'"
            ).fetchone()
            return row[0] if row else "unknown"
        finally:
            conn.close()

    @staticmethod
    def _metadata(conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cards(
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                search_text TEXT NOT NULL,
                embedding BLOB,
                embedding_dim INTEGER
            );
            CREATE TABLE IF NOT EXISTS card_stages(
                card_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                PRIMARY KEY(card_id, stage),
                FOREIGN KEY(card_id) REFERENCES cards(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS metadata(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts
                USING fts5(id UNINDEXED, title, body, tokenize='trigram')
                """
            )
        except sqlite3.OperationalError as exc:
            raise RuntimeError("this Python SQLite build does not provide FTS5 trigram support") from exc

    def _lexical(
        self,
        conn: sqlite3.Connection,
        query: KnowledgeQuery,
        *,
        limit: int,
    ) -> list[tuple[KnowledgeCard, float]]:
        expression, short_terms = _fts_expression(query.text)
        candidates: dict[str, tuple[KnowledgeCard, float]] = {}
        filters, params = _filter_sql(query)

        if expression:
            rows = conn.execute(
                f"""
                SELECT c.payload_json, bm25(cards_fts, 5.0, 1.0) AS lexical_rank
                FROM cards_fts
                JOIN cards c ON c.id = cards_fts.id
                WHERE cards_fts MATCH ? {filters}
                ORDER BY lexical_rank
                LIMIT ?
                """,
                [expression, *params, limit],
            ).fetchall()
            for payload, raw_rank in rows:
                card = KnowledgeCard.model_validate_json(payload)
                if _matches_filters(card, query.filters):
                    candidates[card.id] = (card, -float(raw_rank))

        # FTS5 trigram cannot match one/two-character terms.  The corpus is
        # deliberately small, so a bounded LIKE fallback is clearer than a
        # custom Chinese tokenizer.
        if short_terms:
            like_sql = " OR ".join("c.search_text LIKE ?" for _ in short_terms)
            like_params = [f"%{term}%" for term in short_terms]
            rows = conn.execute(
                f"""
                SELECT c.payload_json
                FROM cards c
                WHERE ({like_sql}) {filters}
                LIMIT ?
                """,
                [*like_params, *params, limit],
            ).fetchall()
            for (payload,) in rows:
                card = KnowledgeCard.model_validate_json(payload)
                if _matches_filters(card, query.filters):
                    candidates.setdefault(card.id, (card, 0.0))
        return sorted(candidates.values(), key=lambda item: item[1], reverse=True)[:limit]

    def _dense(
        self,
        conn: sqlite3.Connection,
        query: KnowledgeQuery,
        embedder: EmbeddingProvider,
    ) -> list[tuple[KnowledgeCard, float]]:
        vector = _normalize(embedder.embed_query(query.text))
        filters, params = _filter_sql(query)
        rows = conn.execute(
            f"""
            SELECT c.payload_json, c.embedding, c.embedding_dim
            FROM cards c
            WHERE c.embedding IS NOT NULL {filters}
            """,
            params,
        ).fetchall()
        scored: list[tuple[KnowledgeCard, float]] = []
        for payload, blob, dim in rows:
            card = KnowledgeCard.model_validate_json(payload)
            if not _matches_filters(card, query.filters):
                continue
            stored = _unpack(blob, dim)
            if len(stored) != len(vector):
                raise ValueError(
                    f"query embedding dim {len(vector)} != stored embedding dim {len(stored)}"
                )
            score = sum(a * b for a, b in zip(vector, stored))
            scored.append((card, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)

    @staticmethod
    def _fuse(
        lexical: list[tuple[KnowledgeCard, float]],
        dense: list[tuple[KnowledgeCard, float]],
        top_k: int,
    ) -> list[RetrievalHit]:
        cards: dict[str, KnowledgeCard] = {}
        fused: dict[str, float] = {}
        lexical_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        for rank, (card, score) in enumerate(lexical, start=1):
            cards[card.id] = card
            lexical_scores[card.id] = score
            fused[card.id] = fused.get(card.id, 0.0) + 1.0 / (_RRF_K + rank)
        for rank, (card, score) in enumerate(dense, start=1):
            cards[card.id] = card
            dense_scores[card.id] = score
            fused[card.id] = fused.get(card.id, 0.0) + 1.0 / (_RRF_K + rank)
        ordered = sorted(fused, key=lambda card_id: (-fused[card_id], card_id))[:top_k]
        return [
            RetrievalHit(
                card=cards[card_id],
                score=fused[card_id],
                lexical_score=lexical_scores.get(card_id),
                dense_score=dense_scores.get(card_id),
            )
            for card_id in ordered
        ]


def _filter_sql(query: KnowledgeQuery) -> tuple[str, list[str]]:
    clauses: list[str] = []
    params: list[str] = []
    if query.kind:
        clauses.append("c.kind = ?")
        params.append(query.kind)
    if query.stage:
        clauses.append(
            "EXISTS (SELECT 1 FROM card_stages s WHERE s.card_id = c.id AND s.stage = ?)"
        )
        params.append(query.stage)
    return (" AND " + " AND ".join(clauses) if clauses else ""), params


def _fts_expression(text: str) -> tuple[str, list[str]]:
    terms: list[str] = []
    short: list[str] = []
    for run in _RUN.findall(text.lower()):
        if len(run) < 3:
            short.append(run)
            continue
        if _CJK.fullmatch(run) and len(run) > 3:
            terms.extend(run[i : i + 3] for i in range(len(run) - 2))
        else:
            terms.append(run)
    terms = list(dict.fromkeys(terms))[:48]
    short = list(dict.fromkeys(short))[:16]
    expression = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
    return expression, short


def _matches_filters(card: KnowledgeCard, filters: dict) -> bool:
    """Match only applicability keys declared by a card; undeclared means general."""
    for key, query_value in filters.items():
        if query_value in (None, "", []):
            continue
        if key not in card.applicability:
            continue
        card_value = card.applicability[key]
        query_values = set(_as_list(query_value))
        card_values = set(_as_list(card_value))
        if query_values.isdisjoint(card_values):
            return False
    return True


def _as_list(value: object) -> list[str]:
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return [str(item).lower() for item in values]


def _normalize(vector: Iterable[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        raise ValueError("embedding vector must not be all zeros")
    return [value / norm for value in values]


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))
