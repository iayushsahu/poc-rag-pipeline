"""Offline FastAPI endpoint tests using dependency overrides and fake RAG components."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import api as api_module
from src.chunker import RecursiveTextChunker
from src.config import Settings
from src.loaders import DocumentLoader
from src.pipeline import RAGPipeline
from src.retriever import Retriever
from tests.test_pipeline import FakeEmbeddings, FakeLLM, InMemoryVectorStore


def _build_test_client(tmp_path: Path, groq_key: str = "test-groq-key") -> tuple[TestClient, RAGPipeline]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    cfg = Settings(
        groq_api_key=groq_key,
        documents_dir=docs_dir,
        database_url="postgresql://postgres:postgres@localhost:5432/rag_db",
        pgvector_table="rag_chunks",
        chunk_size=300,
        chunk_overlap=40,
        top_k=3,
        score_threshold=0.2,
        _env_file=None,
    )
    embeddings = FakeEmbeddings()
    store = InMemoryVectorStore()
    pipeline = RAGPipeline(
        settings=cfg,
        loader=DocumentLoader(),
        chunker=RecursiveTextChunker(cfg.chunk_size, cfg.chunk_overlap),
        embeddings=embeddings,
        vector_store=store,
        retriever=Retriever(embeddings, store, cfg.top_k, cfg.score_threshold),
        llm=FakeLLM(),
    )

    app = api_module.create_app()
    app.dependency_overrides[api_module.get_pipeline] = lambda: pipeline
    return TestClient(app), pipeline


def test_health_and_frontend_served(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    home = client.get("/")
    assert home.status_code == 200
    assert "First RAG" in home.text


def test_status_reports_pgvector_and_key_flag(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path, groq_key="")
    res = client.get("/api/status")
    assert res.status_code == 200
    body = res.json()
    assert body["groq_configured"] is False
    assert body["vector_store"] == "pgvector"
    assert body["pgvector_table"] == "rag_chunks"
    assert body["indexed_chunks"] == 0
    assert body["documents_count"] == 0


def test_upload_list_retrieve_query_stream_and_delete(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)

    # Reject unsupported file type
    bad = client.post(
        "/api/documents/upload",
        files=[("files", ("malware.exe", b"binary", "application/octet-stream"))],
    )
    assert bad.status_code == 400

    # Upload supported markdown document
    content = b"Groq LLM pairs with HuggingFace embeddings and pgvector retrieval."
    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("notes.md", content, "text/markdown"))],
    )
    assert upload.status_code == 201
    upload_data = upload.json()
    assert upload_data["total_chunks_indexed"] == 1
    assert upload_data["collection_count"] == 1
    assert upload_data["uploaded"][0]["filename"] == "notes.md"

    # List documents
    listing = client.get("/api/documents")
    assert listing.status_code == 200
    docs = listing.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["name"] == "notes.md"

    # Retrieval-only endpoint
    retrieve = client.post("/api/retrieve", json={"question": "Groq pgvector"})
    assert retrieve.status_code == 200
    assert len(retrieve.json()["sources"]) == 1

    # Sync RAG query
    query = client.post(
        "/api/query",
        json={"question": "How does Groq work with pgvector?"},
    )
    assert query.status_code == 200
    q_data = query.json()
    assert "[Source 1]" in q_data["answer"]
    assert len(q_data["sources"]) == 1
    assert q_data["usage"]["total_tokens"] == 62

    # SSE streaming query
    with client.stream(
        "POST",
        "/api/query/stream",
        json={"question": "Groq embeddings"},
    ) as stream_res:
        assert stream_res.status_code == 200
        body = "".join(stream_res.iter_text())
        assert "event: sources" in body
        assert "event: token" in body
        assert "event: done" in body
        assert "streams fast" in body

    # Delete document removes file + vectors
    deleted = client.delete("/api/documents/notes.md")
    assert deleted.status_code == 200
    assert deleted.json()["collection_count"] == 0
    assert client.get("/api/documents").json()["documents"] == []

    # Deleting missing file returns 404
    missing = client.delete("/api/documents/notes.md")
    assert missing.status_code == 404


def test_ingest_and_reset_endpoints(tmp_path: Path) -> None:
    client, pipeline = _build_test_client(tmp_path)
    (pipeline.settings.documents_dir / "guide.txt").write_text(
        "RAG uses HuggingFace embeddings stored in pgvector.",
        encoding="utf-8",
    )

    ingest = client.post("/api/ingest", json={"reset": False})
    assert ingest.status_code == 200
    assert ingest.json()["chunks_indexed"] == 1

    reset = client.post("/api/reset")
    assert reset.status_code == 200
    assert reset.json()["collection_count"] == 0


def test_path_traversal_filename_is_sanitized(tmp_path: Path) -> None:
    client, pipeline = _build_test_client(tmp_path)
    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("../../evil.md", b"Safe content about Groq.", "text/markdown"))],
    )
    assert upload.status_code == 201
    assert upload.json()["uploaded"][0]["filename"] == "evil.md"
    assert (pipeline.settings.documents_dir / "evil.md").exists()
