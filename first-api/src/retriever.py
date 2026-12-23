"""Semantic retriever with score filtering and duplicate removal."""

from __future__ import annotations

from src.embeddings import EmbeddingProvider
from src.schemas import RetrievalResult
from src.vector_store import VectorStore


class Retriever:
    """Embeds a user query and retrieves the most relevant unique chunks."""

    def __init__(
        self,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        default_top_k: int = 4,
        score_threshold: float = 0.25,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.score_threshold = score_threshold

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks above the similarity threshold."""
        cleaned = query.strip()
        if not cleaned:
            return []

        limit = top_k if top_k is not None else self.default_top_k
        threshold = score_threshold if score_threshold is not None else self.score_threshold

        query_embedding = self.embeddings.embed_query(cleaned)
        # Fetch extra candidates so deduplication still leaves up to `limit` items
        raw_results = self.vector_store.query(query_embedding, top_k=max(limit * 2, limit))

        filtered: list[RetrievalResult] = []
        seen_texts: set[str] = set()

        for item in raw_results:
            if item.score < threshold:
                continue
            normalized = " ".join(item.chunk.content.lower().split())
            if normalized in seen_texts:
                continue
            seen_texts.add(normalized)
            filtered.append(item)
            if len(filtered) >= limit:
                break

        return filtered
