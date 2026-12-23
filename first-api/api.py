"""FastAPI application exposing the RAG pipeline and serving the web frontend."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api_schemas import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentsListResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    ResetResponse,
    RetrieveRequest,
    RetrieveResponse,
    SourceItem,
    StatusResponse,
    UploadedFileResult,
    UploadResponse,
)
from src.config import Settings, get_settings
from src.loaders import SUPPORTED_EXTENSIONS
from src.logger import get_logger
from src.pipeline import RAGPipeline
from src.schemas import RetrievalResult

logger = get_logger(__name__)

FRONTEND_DIR = ROOT_DIR / "frontend"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per file
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB


def _is_groq_configured(settings: Settings) -> bool:
    key = settings.groq_api_key.strip()
    return bool(key) and key != "your_groq_api_key_here"


def _sanitize_filename(raw_name: str | None) -> str:
    if not raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is missing a filename.",
        )
    # Strip any directory components to prevent path traversal
    name = Path(raw_name.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."} or name.startswith("."):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid filename: '{raw_name}'.",
        )
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}.",
        )
    return name


def _resolve_doc_path(docs_dir: Path, filename: str) -> Path:
    docs_root = docs_dir.resolve()
    safe_name = Path(filename.replace("\\", "/")).name
    if safe_name != filename or not safe_name or safe_name in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid document name: '{filename}'.",
        )
    target = (docs_root / safe_name).resolve()
    if not target.is_relative_to(docs_root):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document path.",
        )
    return target


def _list_document_files(docs_dir: Path) -> list[DocumentInfo]:
    if not docs_dir.exists():
        return []
    docs: list[DocumentInfo] = []
    files = sorted(
        (
            p
            for p in docs_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in files:
        stat = path.stat()
        docs.append(
            DocumentInfo(
                name=path.name,
                extension=path.suffix.lower().lstrip("."),
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            )
        )
    return docs


def _serialize_sources(results: list[RetrievalResult]) -> list[SourceItem]:
    items: list[SourceItem] = []
    for idx, res in enumerate(results, start=1):
        meta = res.chunk.metadata
        page_raw = meta.get("page")
        page = int(page_raw) if isinstance(page_raw, (int, float)) else None
        items.append(
            SourceItem(
                index=idx,
                chunk_id=res.chunk.chunk_id,
                source=str(meta.get("source", "unknown")),
                page=page,
                score=round(float(res.score), 4),
                content=res.chunk.content,
            )
        )
    return items


def _sse_event(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@lru_cache(maxsize=1)
def _cached_pipeline() -> RAGPipeline:
    return RAGPipeline.from_settings(get_settings(), require_llm=False)


def get_pipeline() -> RAGPipeline:
    """FastAPI dependency returning the shared RAGPipeline instance."""
    return _cached_pipeline()


def create_app() -> FastAPI:
    app = FastAPI(
        title="First RAG API",
        description=(
            "FastAPI backend extending the structured RAG pipeline with document upload, "
            "management, vector retrieval, and Groq-powered Q&A (standard & streaming)."
        ),
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/api/status", response_model=StatusResponse, tags=["System"])
    def get_status(pipeline: RAGPipeline = Depends(get_pipeline)) -> StatusResponse:
        info = pipeline.status()
        cfg = pipeline.settings
        docs = _list_document_files(cfg.documents_dir)
        return StatusResponse(
            groq_configured=_is_groq_configured(cfg),
            groq_model=str(info["groq_model"]),
            embedding_backend=str(info["embedding_backend"]),
            embedding_model=str(info["embedding_model"]),
            vector_store=str(info["vector_store"]),
            pgvector_table=str(info["pgvector_table"]),
            documents_dir=str(info["documents_dir"]),
            collection_name=str(info["collection_name"]),
            indexed_chunks=int(info["indexed_chunks"]),
            documents_count=len(docs),
            chunk_size=int(info["chunk_size"]),
            chunk_overlap=int(info["chunk_overlap"]),
            top_k=int(info["top_k"]),
            score_threshold=float(info["score_threshold"]),
            supported_extensions=sorted(SUPPORTED_EXTENSIONS),
        )

    @app.get("/api/documents", response_model=DocumentsListResponse, tags=["Documents"])
    def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> DocumentsListResponse:
        docs = _list_document_files(pipeline.settings.documents_dir)
        return DocumentsListResponse(
            documents=docs,
            total_chunks=pipeline.vector_store.count(),
        )

    @app.post(
        "/api/documents/upload",
        response_model=UploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
    )
    async def upload_documents(
        files: list[UploadFile] = File(...),
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> UploadResponse:
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please attach at least one file to upload.",
            )

        docs_dir = pipeline.settings.documents_dir
        docs_dir.mkdir(parents=True, exist_ok=True)

        uploaded_results: list[UploadedFileResult] = []
        total_chunks_indexed = 0

        for upload in files:
            safe_name = _sanitize_filename(upload.filename)
            destination = (docs_dir / safe_name).resolve()
            if not destination.is_relative_to(docs_dir.resolve()):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid destination path.",
                )

            size_bytes = 0
            try:
                with destination.open("wb") as out_file:
                    while True:
                        chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        size_bytes += len(chunk)
                        if size_bytes > MAX_UPLOAD_BYTES:
                            out_file.close()
                            destination.unlink(missing_ok=True)
                            raise HTTPException(
                                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                detail=f"'{safe_name}' exceeds the 25 MB upload limit.",
                            )
                        out_file.write(chunk)
            finally:
                await upload.close()

            if size_bytes == 0:
                destination.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"'{safe_name}' is empty.",
                )

            try:
                summary = await run_in_threadpool(pipeline.ingest, path=destination, reset=False)
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("Failed to ingest uploaded file '%s'", safe_name)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Saved '{safe_name}', but indexing failed: {exc}",
                ) from exc

            total_chunks_indexed += summary.chunks_indexed
            uploaded_results.append(
                UploadedFileResult(
                    filename=safe_name,
                    size_bytes=size_bytes,
                    chunks_indexed=summary.chunks_indexed,
                    documents_loaded=summary.documents_loaded,
                )
            )

        return UploadResponse(
            uploaded=uploaded_results,
            total_chunks_indexed=total_chunks_indexed,
            collection_count=pipeline.vector_store.count(),
        )

    @app.delete(
        "/api/documents/{filename}",
        response_model=DeleteDocumentResponse,
        tags=["Documents"],
    )
    def delete_document(
        filename: str,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> DeleteDocumentResponse:
        target = _resolve_doc_path(pipeline.settings.documents_dir, filename)
        if not target.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{filename}' not found.",
            )

        pipeline.vector_store.delete_by_source(target.name)
        target.unlink()
        return DeleteDocumentResponse(
            filename=target.name,
            deleted_file=True,
            collection_count=pipeline.vector_store.count(),
        )

    @app.post("/api/ingest", response_model=IngestResponse, tags=["Documents"])
    def ingest_all(
        payload: IngestRequest | None = None,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> IngestResponse:
        should_reset = payload.reset if payload else False
        try:
            summary = pipeline.ingest(path=pipeline.settings.documents_dir, reset=should_reset)
        except Exception as exc:
            logger.exception("Ingestion failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Ingestion failed: {exc}",
            ) from exc

        return IngestResponse(
            files_loaded=summary.files_loaded,
            documents_loaded=summary.documents_loaded,
            chunks_indexed=summary.chunks_indexed,
            collection_count=summary.collection_count,
        )

    @app.post("/api/retrieve", response_model=RetrieveResponse, tags=["RAG"])
    def retrieve_chunks(
        payload: RetrieveRequest,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> RetrieveResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Question cannot be empty.",
            )
        results = pipeline.retrieve(
            question,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
        )
        return RetrieveResponse(
            question=question,
            sources=_serialize_sources(results),
        )

    @app.post("/api/query", response_model=QueryResponse, tags=["RAG"])
    def query_rag(
        payload: QueryRequest,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> QueryResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Question cannot be empty.",
            )
        history = [msg.model_dump() for msg in payload.chat_history] or None
        try:
            response = pipeline.query(
                question,
                top_k=payload.top_k,
                score_threshold=payload.score_threshold,
                chat_history=history,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Query failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Query failed: {exc}",
            ) from exc

        return QueryResponse(
            question=response.question,
            answer=response.answer,
            sources=_serialize_sources(response.sources),
            model=response.model,
            usage=response.usage,
        )

    @app.post("/api/query/stream", tags=["RAG"])
    def stream_query_rag(
        payload: QueryRequest,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> StreamingResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Question cannot be empty.",
            )
        history = [msg.model_dump() for msg in payload.chat_history] or None

        def event_generator() -> Iterator[str]:
            try:
                sources, token_stream = pipeline.stream_query(
                    question,
                    top_k=payload.top_k,
                    score_threshold=payload.score_threshold,
                    chat_history=history,
                )
                serialized = [item.model_dump() for item in _serialize_sources(sources)]
                yield _sse_event("sources", {"sources": serialized})
                for token in token_stream:
                    yield _sse_event("token", {"token": token})
                yield _sse_event("done", {"model": pipeline.settings.groq_model})
            except Exception as exc:
                logger.exception("Streaming query failed")
                yield _sse_event("error", {"detail": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/reset", response_model=ResetResponse, tags=["System"])
    def reset_index(pipeline: RAGPipeline = Depends(get_pipeline)) -> ResetResponse:
        pipeline.reset()
        return ResetResponse(
            message="Vector store collection cleared.",
            collection_count=pipeline.vector_store.count(),
        )

    return app


app = create_app()
