"""Optional local dense embeddings.

The SQLite/BM25 baseline has no optional dependency.  Dense retrieval is enabled
by installing ``agent-mfem[rag]`` and passing this provider while building and
querying the index.
"""

from __future__ import annotations

from typing import Protocol, Sequence


class EmbeddingProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbeddingProvider:
    """Chinese-first BGE adapter with the retrieval instruction from its model card."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        *,
        query_prefix: str = "为这个句子生成表示以用于检索相关文章：",
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Dense RAG requires the optional dependency: pip install -e '.[rag]'"
            ) from exc
        self._model_name = model_name
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            [self.query_prefix + text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()
