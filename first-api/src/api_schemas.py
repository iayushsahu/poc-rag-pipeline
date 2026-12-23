"""Pydantic request and response schemas for the FastAPI RAG server."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class StatusResponse(BaseModel):
    groq_configured: bool
    groq_model: str
    embedding_backend: str
    embedding_model: str
    vector_store: str
    pgvector_table: str
    documents_dir: str
    collection_name: str
    indexed_chunks: int
    documents_count: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    score_threshold: float
    supported_extensions: list[str]


class DocumentInfo(BaseModel):
    name: str
    extension: str
    size_bytes: int
    modified_at: str


class DocumentsListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_chunks: int


class UploadedFileResult(BaseModel):
    filename: str
    size_bytes: int
    chunks_indexed: int
    documents_loaded: int


class UploadResponse(BaseModel):
    uploaded: list[UploadedFileResult]
    total_chunks_indexed: int
    collection_count: int


class DeleteDocumentResponse(BaseModel):
    filename: str
    deleted_file: bool
    collection_count: int


class IngestRequest(BaseModel):
    reset: bool = False


class IngestResponse(BaseModel):
    files_loaded: int
    documents_loaded: int
    chunks_indexed: int
    collection_count: int


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1)


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class SourceItem(BaseModel):
    index: int
    chunk_id: str
    source: str
    page: int | None = None
    score: float
    content: str


class RetrieveResponse(BaseModel):
    question: str
    sources: list[SourceItem]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    chat_history: list[ChatMessage] = Field(default_factory=list)


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
    model: str
    usage: dict[str, int] = Field(default_factory=dict)


class ResetResponse(BaseModel):
    message: str
    collection_count: int
