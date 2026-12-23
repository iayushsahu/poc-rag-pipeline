"""Shared data models passed across RAG pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Metadata = dict[str, Any]


@dataclass(slots=True)
class Document:
    """A raw loaded document (or single page of a multi-page file)."""

    content: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    """A chunk of text ready for embedding and vector indexing."""

    chunk_id: str
    content: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalResult:
    """A retrieved chunk paired with its cosine similarity score (0.0 to 1.0)."""

    chunk: Chunk
    score: float


@dataclass(slots=True)
class IngestionSummary:
    """Metrics returned after indexing documents into the vector store."""

    files_loaded: int
    documents_loaded: int
    chunks_indexed: int
    collection_count: int


@dataclass(slots=True)
class RAGResponse:
    """Final answer and supporting evidence produced by the RAG pipeline."""

    question: str
    answer: str
    sources: list[RetrievalResult]
    model: str
    usage: dict[str, int] = field(default_factory=dict)
