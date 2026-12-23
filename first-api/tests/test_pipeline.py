"""Offline unit and integration tests for the structured RAG pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from src.chunker import RecursiveTextChunker
from src.config import Settings
from src.embeddings import EmbeddingProvider, HuggingFaceAPIEmbeddings, _coerce_vector
from src.llm import LLMClient, LLMResult
from src.loaders import DocumentLoader
from src.pipeline import NO_CONTEXT_MESSAGE, RAGPipeline
from src.prompts import build_rag_messages, format_context
from src.retriever import Retriever
from src.schemas import Chunk, Document, RetrievalResult
from src.vector_store import VectorStore


class FakeEmbeddings(EmbeddingProvider):
    """Deterministic bag-of-words style vector embedder for offline tests."""

    model_name = "fake-hf-embedder"
    _vocab = ("rag", "groq", "huggingface", "embeddings", "pgvector", "chunk", "retrieval", "llm")

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(term)) for term in self._vocab]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return [0.0] * len(self._vocab)
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class InMemoryVectorStore(VectorStore):
    """Minimal cosine-similarity vector store for testing."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Mismatched chunks and embeddings lengths.")
        for chunk, vec in zip(chunks, embeddings):
            self._items[chunk.chunk_id] = (chunk, vec)

    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalResult]:
        q_norm = math.sqrt(sum(v * v for v in query_embedding))
        results: list[RetrievalResult] = []
        for chunk, vec in self._items.values():
            v_norm = math.sqrt(sum(v * v for v in vec))
            if q_norm == 0.0 or v_norm == 0.0:
                score = 0.0
            else:
                score = sum(a * b for a, b in zip(query_embedding, vec)) / (q_norm * v_norm)
            results.append(RetrievalResult(chunk=chunk, score=max(0.0, min(1.0, score))))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def delete_by_source(self, source: str) -> None:
        self._items = {
            cid: pair
            for cid, pair in self._items.items()
            if pair[0].metadata.get("source") != source
        }

    def count(self) -> int:
        return len(self._items)

    def reset(self) -> None:
        self._items.clear()


class FakeLLM(LLMClient):
    """Captures prompts and returns predictable responses."""

    model = "fake-groq-model"

    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] = []

    def generate(self, messages: Sequence[dict[str, str]]) -> LLMResult:
        self.last_messages = list(messages)
        return LLMResult(
            content="Groq provides fast inference for RAG pipelines [Source 1].",
            model=self.model,
            usage={"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
        )

    def stream(self, messages: Sequence[dict[str, str]]) -> Iterator[str]:
        self.last_messages = list(messages)
        yield "Groq "
        yield "streams fast [Source 1]."


def test_settings_validation_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        Settings(chunk_size=100, chunk_overlap=100, _env_file=None)


def test_settings_require_groq_key() -> None:
    cfg = Settings(groq_api_key="your_groq_api_key_here", _env_file=None)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        cfg.require_groq_api_key()


def test_hf_api_embeddings_requires_token() -> None:
    with pytest.raises(ValueError, match="HF_TOKEN"):
        HuggingFaceAPIEmbeddings(hf_token="")


def test_coerce_vector_pools_2d_and_normalizes() -> None:
    vec = _coerce_vector([[2.0, 0.0], [2.0, 6.0]])
    assert len(vec) == 2
    norm = math.sqrt(sum(v * v for v in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)
    assert vec[1] > vec[0]


def test_settings_validation_rejects_bad_table_name() -> None:
    with pytest.raises(ValueError, match="pgvector_table"):
        Settings(pgvector_table="rag; DROP TABLE users;", _env_file=None)


def test_settings_parse_optional_embedding_dim() -> None:
    assert Settings(embedding_dim="", _env_file=None).embedding_dim is None
    assert Settings(embedding_dim="384", _env_file=None).embedding_dim == 384


def test_document_loader_supports_multiple_formats(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("# Title\nRAG uses retrieval.", encoding="utf-8")
    (tmp_path / "data.json").write_text(json.dumps({"provider": "Groq"}), encoding="utf-8")
    (tmp_path / "table.csv").write_text("tool,role\npgvector,vector store\n", encoding="utf-8")
    (tmp_path / "ignored.bin").write_bytes(b"\x00\x01")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")

    loader = DocumentLoader()
    docs = loader.load(tmp_path)

    sources = {doc.metadata["source"] for doc in docs}
    assert sources == {"note.md", "data.json", "table.csv"}
    csv_doc = next(doc for doc in docs if doc.metadata["source"] == "table.csv")
    assert "pgvector" in csv_doc.content


def test_chunker_splits_with_overlap_and_metadata() -> None:
    paragraph = " ".join(["RAG combines retrieval with generation."] * 10)
    doc = Document(content=f"{paragraph}\n\n{paragraph}", metadata={"source": "guide.md"})
    chunker = RecursiveTextChunker(chunk_size=180, chunk_overlap=40)

    chunks = chunker.chunk_documents([doc])

    assert len(chunks) > 2
    assert all(len(c.content) <= 180 for c in chunks)
    assert all(c.metadata["source"] == "guide.md" for c in chunks)
    assert all(c.metadata["total_chunks"] == len(chunks) for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_retriever_deduplicates_and_applies_threshold() -> None:
    embeddings = FakeEmbeddings()
    store = InMemoryVectorStore()
    c1 = Chunk(chunk_id="c1", content="Groq runs LLM inference quickly.", metadata={"source": "a.md"})
    c2 = Chunk(chunk_id="c2", content="Groq runs   LLM inference quickly.", metadata={"source": "b.md"})
    c3 = Chunk(chunk_id="c3", content="Unrelated cooking recipe.", metadata={"source": "c.md"})
    store.upsert([c1, c2, c3], embeddings.embed_documents([c1.content, c2.content, c3.content]))

    retriever = Retriever(embeddings, store, default_top_k=3, score_threshold=0.3)
    results = retriever.retrieve("Groq LLM")

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c1"


def test_prompts_format_sources_and_messages() -> None:
    chunk = Chunk(chunk_id="1", content="Sample fact.", metadata={"source": "doc.pdf", "page": 3})
    results = [RetrievalResult(chunk=chunk, score=0.876)]

    formatted = format_context(results)
    assert "[Source 1] (doc.pdf, page 3 | relevance: 0.876)" in formatted
    assert "Sample fact." in formatted

    messages = build_rag_messages("What is the fact?", results, chat_history=[{"role": "user", "content": "Hi"}])
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "Hi"}
    assert "What is the fact?" in messages[-1]["content"]


def test_pipeline_end_to_end_ingest_query_reingest_and_stream(tmp_path: Path) -> None:
    doc_file = tmp_path / "rag.md"
    doc_file.write_text(
        "Groq LLM inference pairs well with HuggingFace embeddings and pgvector retrieval.",
        encoding="utf-8",
    )

    cfg = Settings(
        groq_api_key="test-key",
        documents_dir=tmp_path,
        database_url="postgresql://postgres:postgres@localhost:5432/rag_db",
        pgvector_table="rag_chunks",
        chunk_size=200,
        chunk_overlap=30,
        top_k=2,
        score_threshold=0.2,
        _env_file=None,
    )
    embeddings = FakeEmbeddings()
    store = InMemoryVectorStore()
    llm = FakeLLM()
    pipeline = RAGPipeline(
        settings=cfg,
        loader=DocumentLoader(),
        chunker=RecursiveTextChunker(cfg.chunk_size, cfg.chunk_overlap),
        embeddings=embeddings,
        vector_store=store,
        retriever=Retriever(embeddings, store, cfg.top_k, cfg.score_threshold),
        llm=llm,
    )

    # Initial ingest
    summary = pipeline.ingest()
    assert summary.files_loaded == 1
    assert summary.chunks_indexed == 1
    assert summary.collection_count == 1

    # Re-ingesting updated file replaces previous chunk cleanly
    doc_file.write_text(
        "Updated Groq LLM guide using HuggingFace embeddings and pgvector retrieval.",
        encoding="utf-8",
    )
    summary2 = pipeline.ingest()
    assert summary2.collection_count == 1

    # Grounded query
    response = pipeline.query("How does Groq work with HuggingFace embeddings?")
    assert "[Source 1]" in response.answer
    assert response.model == "fake-groq-model"
    assert response.usage["total_tokens"] == 62
    assert len(response.sources) == 1
    assert "Updated Groq LLM guide" in llm.last_messages[-1]["content"]

    # Out-of-domain query returns safe fallback without calling LLM
    llm.last_messages = []
    no_hit = pipeline.query("What is the weather on Mars?")
    assert no_hit.answer == NO_CONTEXT_MESSAGE
    assert no_hit.sources == []
    assert llm.last_messages == []

    # Streaming query
    sources, stream = pipeline.stream_query("Groq embeddings")
    assert len(sources) == 1
    assert "".join(stream) == "Groq streams fast [Source 1]."

    # Status & reset
    assert pipeline.status()["indexed_chunks"] == 1
    pipeline.reset()
    assert pipeline.status()["indexed_chunks"] == 0
