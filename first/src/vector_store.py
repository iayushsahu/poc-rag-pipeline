"""Vector store abstraction and persistent ChromaDB implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.logger import get_logger
from src.schemas import Chunk, RetrievalResult

logger = get_logger(__name__)


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool | None]:
    """Ensure metadata values satisfy ChromaDB scalar type constraints."""
    sanitized: dict[str, str | int | float | bool | None] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            sanitized[str(key)] = value
        else:
            sanitized[str(key)] = str(value)
    return sanitized


class VectorStore(ABC):
    """Abstract vector database interface for storing and querying chunk embeddings."""

    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None:
        """Insert or update chunks with their embedding vectors."""

    @abstractmethod
    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalResult]:
        """Return the top-k most similar chunks ordered by descending similarity score."""

    @abstractmethod
    def delete_by_source(self, source: str) -> None:
        """Remove all indexed chunks originating from the given source identifier."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunks."""

    @abstractmethod
    def reset(self) -> None:
        """Delete all stored chunks from the collection."""


class ChromaVectorStore(VectorStore):
    """Persistent ChromaDB vector store using cosine similarity."""

    def __init__(self, persist_dir: str | Path, collection_name: str = "rag_documents") -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "chromadb is required for ChromaVectorStore. "
                "Install it with `pip install chromadb`."
            ) from exc

        self.persist_dir = Path(persist_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=list(embeddings),
            metadatas=[_sanitize_metadata(chunk.metadata) for chunk in chunks],
        )
        logger.debug("Upserted %d chunk(s) into collection '%s'", len(chunks), self.collection_name)

    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalResult]:
        total = self.count()
        if total == 0:
            return []

        n_results = min(max(top_k, 1), total)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievalResult] = []
        for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            # Chroma cosine distance is in [0, 2]; convert to similarity in [-1, 1] and clamp
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            chunk = Chunk(
                chunk_id=chunk_id,
                content=content or "",
                metadata=dict(metadata or {}),
            )
            results.append(RetrievalResult(chunk=chunk, score=similarity))

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def delete_by_source(self, source: str) -> None:
        self._collection.delete(where={"source": source})

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()
        logger.info("Reset vector store collection '%s'", self.collection_name)
