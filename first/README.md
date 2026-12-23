# First RAG Pipeline — Complete Guide (Groq API + Hugging Face Embeddings + pgvector)

Welcome! This README is written to **teach you everything built inside `first/`** — what Retrieval-Augmented Generation (RAG) is, why this project is structured the way it is, how every single file works under the hood, and how to run, extend, and test it.

---

## Table of Contents

1. [What Is RAG (and Why Do We Need It)?](#1-what-is-rag-and-why-do-we-need-it)
2. [How the Pipeline Works (End-to-End Flow)](#2-how-the-pipeline-works-end-to-end-flow)
3. [Folder Structure at a Glance](#3-folder-structure-at-a-glance)
4. [File-by-File Deep Dive (What Every File Teaches & Does)](#4-file-by-file-deep-dive-what-every-file-teaches--does)
   - [Configuration, Docker & Packaging Files](#configuration-docker--packaging-files)
   - [Core Pipeline Modules (`src/`)](#core-pipeline-modules-src)
   - [Entry Point, Sample Data & Tests](#entry-point-sample-data--tests)
5. [Key Concepts Explained Simply](#5-key-concepts-explained-simply)
6. [How to Set Up & Run It](#6-how-to-set-up--run-it)
7. [CLI Commands & Examples](#7-cli-commands--examples)
8. [Using the Pipeline from Python Code](#8-using-the-pipeline-from-python-code)
9. [Running the Offline Test Suite](#9-running-the-offline-test-suite)
10. [How to Customize or Extend This Pipeline](#10-how-to-customize-or-extend-this-pipeline)
11. [Troubleshooting & Next Steps](#11-troubleshooting--next-steps)

---

## 1. What Is RAG (and Why Do We Need It)?

Large Language Models (LLMs) are trained on public data up to a cutoff date. They **do not** know about your private PDFs, company docs, notes, or recent updates — and if you ask anyway, they may **hallucinate** (confidently invent wrong answers).

**Retrieval-Augmented Generation (RAG)** solves this in two phases:

1. **Indexing (offline / ingestion):** Read your documents, split them into small searchable chunks, convert each chunk into a numeric vector (**embedding**), and save them in **PostgreSQL with `pgvector`**.
2. **Querying (online / answering):** When a user asks a question, convert the question into a vector too, find the closest matching chunks using cosine similarity (`<=>`), paste those chunks into the LLM prompt as context, and ask the **Groq LLM** to answer **strictly using that context** with inline citations like `[Source 1]`.

Why **Groq + Hugging Face Embeddings + pgvector**?
- **Groq API** gives ultra-fast LLM inference, so answers and streamed tokens come back almost instantly.
- **Hugging Face embeddings** (`BAAI/bge-small-en-v1.5` by default) are free, open-weight, strong for retrieval, and can run **locally** via `sentence-transformers` (zero per-token cost, no HF token required) or remotely via the **Hugging Face Inference API**.
- **PostgreSQL + pgvector** stores vectors, chunk text, JSONB metadata, and standard relational filters in **one battle-tested database** with HNSW approximate nearest-neighbor indexing.

---

## 2. How the Pipeline Works (End-to-End Flow)

```text
PHASE 1: INGESTION (python main.py ingest)
==========================================
[data/documents/*]
       |
       v
  DocumentLoader        (src/loaders.py)       -> list[Document]
       |
       v
  RecursiveTextChunker  (src/chunker.py)       -> list[Chunk]  (with overlap + deterministic IDs)
       |
       v
  EmbeddingProvider     (src/embeddings.py)    -> list[list[float]] (normalized vectors)
       |
       v
  PgVectorStore         (src/vector_store.py)  -> PostgreSQL + pgvector (HNSW cosine index)


PHASE 2: QUERYING (python main.py query / chat)
===============================================
[User Question]
       |
       v
  EmbeddingProvider     (src/embeddings.py)    -> query vector (with BGE query prefix)
       |
       v
  Retriever             (src/retriever.py)     -> top-k search (<=>), threshold, deduplication
       |
       +--> (no relevant chunks?) --> safe fallback message (saves an LLM call!)
       |
       v
  Prompt Builder        (src/prompts.py)       -> system rules + [Source 1..N] + history + question
       |
       v
  GroqLLMClient         (src/llm.py)           -> Groq Chat Completions (sync or streaming)
       |
       v
  RAGResponse           (src/schemas.py)       -> answer + supporting sources + token usage
```

---

## 3. Folder Structure at a Glance

```text
first/
├── .env.example                    # Template for API keys, DATABASE_URL & pipeline settings
├── .gitignore                      # Keeps secrets, venvs & caches out of Git
├── docker-compose.yml              # One-command PostgreSQL 16 + pgvector server
├── pyproject.toml                  # Python project metadata and pytest configuration
├── requirements.txt                # Dependencies to install with pip
├── main.py                         # Command-line interface (ingest, query, chat, status, reset)
├── README.md                       # This guide
├── data/
│   └── documents/
│       └── sample_rag_overview.md  # Sample document ready to ingest right away
├── src/
│   ├── __init__.py                 # Public package exports
│   ├── config.py                   # Typed settings loaded from .env (Pydantic)
│   ├── schemas.py                  # Shared data models passed between stages
│   ├── logger.py                   # Clean timestamped console logger
│   ├── loaders.py                  # Multi-format file loader (.txt, .md, .pdf, .json, .csv)
│   ├── chunker.py                  # Recursive text splitter with overlap & chunk IDs
│   ├── embeddings.py               # Hugging Face embeddings (local + Inference API)
│   ├── vector_store.py             # VectorStore interface + PostgreSQL pgvector backend
│   ├── retriever.py                # Top-k similarity search + filtering + deduplication
│   ├── prompts.py                  # Grounded system prompt & citation formatter
│   ├── llm.py                      # Groq SDK wrapper (generate + stream)
│   └── pipeline.py                 # RAGPipeline orchestrator connecting every stage
└── tests/
    ├── __init__.py
    └── test_pipeline.py            # Offline unit & integration tests using fakes
```

---

## 4. File-by-File Deep Dive (What Every File Teaches & Does)

### Configuration, Docker & Packaging Files

#### `docker-compose.yml`
- Launches **`pgvector/pgvector:pg16`** locally on port `5432` with persistent volume `pgvector_data` and a health check.
- Run `docker compose up -d` inside `first/` and PostgreSQL + pgvector is ready in seconds.

#### `.env.example`
- **What it teaches:** Never hardcode API keys or database credentials in code. Copy `.env.example` to `.env` and fill in values locally.
- **Notable settings:**
  - `GROQ_API_KEY`: Your secret key from Groq Console.
  - `GROQ_MODEL`: Defaults to `openai/gpt-oss-20b` (fast production model). Alternative: `openai/gpt-oss-120b`.
  - `EMBEDDING_BACKEND`: `local` (`sentence-transformers`) or `api` (Hugging Face Inference API using `HF_TOKEN`).
  - `DATABASE_URL`: PostgreSQL connection string (`postgresql://postgres:postgres@localhost:5432/rag_db`).
  - `PGVECTOR_TABLE`: Table storing vectors and metadata (`rag_chunks`). Validated strictly to prevent SQL injection.
  - `COLLECTION_NAME`: Logical namespace column inside the table (`rag_documents`) so one table can store multiple collections.
  - `EMBEDDING_DIM`: Optional fixed dimension (e.g. `384`). Leave empty to auto-detect from the first ingested chunk.

#### `.gitignore`, `requirements.txt` & `pyproject.toml`
- `.gitignore` excludes `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, and local caches.
- `requirements.txt` and `pyproject.toml` list `groq`, `sentence-transformers`, `huggingface-hub`, `psycopg[binary]`, `pgvector`, `pypdf`, `pydantic`, `pydantic-settings`, `python-dotenv`, and `pytest`.

---

### Core Pipeline Modules (`src/`)

#### `src/__init__.py`
- Exports the public classes (`RAGPipeline`, `Settings`, `get_settings`, `Document`, `Chunk`, `RetrievalResult`, `IngestionSummary`, `RAGResponse`).

#### `src/config.py`
- Uses **Pydantic Settings** (`BaseSettings`) anchored to `first/.env`.
- Validates `chunk_overlap < chunk_size`, validates `pgvector_table` against `^[A-Za-z_][A-Za-z0-9_]*$`, parses optional `embedding_dim`, and provides `require_groq_api_key()`.

#### `src/schemas.py`
- Typed `@dataclass(slots=True)` contracts: `Document`, `Chunk`, `RetrievalResult`, `IngestionSummary`, `RAGResponse`.

#### `src/logger.py`
- Consistent stdout console logger (`timestamp | LEVEL | module | message`) without duplicate handlers.

#### `src/loaders.py`
- `DocumentLoader` loads `.txt`, `.md`, `.pdf` (one `Document` per page with `page` metadata), `.json` (pretty-printed), and `.csv` (`col: val | col: val`).

#### `src/chunker.py`
- `RecursiveTextChunker` splits along `("\n\n", "\n", ". ", " ", "")`, merges up to `chunk_size`, overlaps by `chunk_overlap`, preserves metadata, and creates deterministic IDs `chunk_<index>_<sha256[:16]>`.

#### `src/embeddings.py`
- `EmbeddingProvider` ABC with:
  - `HuggingFaceLocalEmbeddings` (`sentence-transformers`, L2-normalized, adds BGE retrieval prompt prefix on queries).
  - `HuggingFaceAPIEmbeddings` (`huggingface_hub.InferenceClient.feature_extraction`, handles 1D and 2D token mean-pooling + L2 normalization).

#### `src/vector_store.py`
- Defines the `VectorStore` ABC and **`PgVectorStore`** backed by PostgreSQL + `pgvector` (`psycopg` v3):
  - Enables the extension (`CREATE EXTENSION IF NOT EXISTS vector`) and calls `register_vector(conn)`.
  - Wraps float lists with `pgvector.Vector(...)` (works with plain Python lists — no NumPy required).
  - Lazily creates the table on first `upsert()` with `embedding vector(dim)`, `metadata JSONB`, composite primary key `(collection_name, chunk_id)`, B-tree indexes for collection/source filtering, and an **HNSW cosine index** (`USING hnsw (embedding vector_cosine_ops)`).
  - Uses pgvector's cosine distance operator `<=>` and converts distance to similarity: `1 - (embedding <=> %s)`.
  - Uses `psycopg.sql.Identifier` for all table/index names and parameterized `%s` placeholders for values (safe against SQL injection).
  - Uses short-lived connections per operation (`with self._connect() as conn:`) so concurrent calls are thread-safe.
  - Checks `to_regclass(...)` in `query()`, `count()`, `delete_by_source()`, and `reset()` so calling `status()` on a brand-new database returns `0` cleanly instead of failing.

#### `src/retriever.py`
- Embeds the query, fetches extra candidates (`max(limit * 2, limit)`), filters by `score_threshold`, deduplicates normalized text, and returns top `k`.

#### `src/prompts.py`
- Grounded `SYSTEM_PROMPT`, numbered `[Source N]` context formatter, and `build_rag_messages()` supporting optional `chat_history`.

#### `src/llm.py`
- `LLMClient` ABC + `GroqLLMClient` wrapping the official `groq` Python SDK with both `generate()` (returns text + token usage) and `stream()` (yields tokens live).

#### `src/pipeline.py`
- `RAGPipeline` facade orchestrating all stages:
  - `from_settings()` wires `DocumentLoader`, `RecursiveTextChunker`, `create_embedding_provider()`, `PgVectorStore`, `Retriever`, and lazily initialized `GroqLLMClient`.
  - `ingest()` removes stale chunks for re-ingested sources before upserting new chunks (idempotent).
  - `retrieve()` searches pgvector without calling Groq.
  - `query()` / `stream_query()` short-circuit with `NO_CONTEXT_MESSAGE` when no chunks pass `score_threshold`.
  - `status()` reports models, `vector_store: "pgvector"`, `pgvector_table`, and chunk count.

---

### Entry Point, Sample Data & Tests

- **`main.py`**: CLI with `ingest`, `query`, `chat`, `status`, and `reset` subcommands.
- **`data/documents/sample_rag_overview.md`**: Ready-to-ingest sample document.
- **`tests/test_pipeline.py`**: 11 offline unit & integration tests using in-memory fakes (zero database, GPU, or API key required).

---

## 5. Key Concepts Explained Simply

| Concept | Simple Explanation | Where It Lives |
| --- | --- | --- |
| **Chunking & Overlap** | Cutting text into focused pieces with a small repeated tail so context isn't lost at boundaries. | `src/chunker.py` |
| **Embedding** | Turning text into a numeric vector where similar meanings sit close together. | `src/embeddings.py` |
| **L2 Normalization** | Scaling every vector to length `1.0` so angle alone measures similarity. | `src/embeddings.py` |
| **pgvector `<=>` Operator** | PostgreSQL cosine distance (`0` = identical, `2` = opposite). Similarity is `1 - distance`. | `src/vector_store.py` |
| **HNSW Index** | Fast approximate nearest-neighbor graph index inside PostgreSQL for vector search. | `src/vector_store.py` |
| **Score Threshold** | Minimum similarity required to pass a chunk to Groq. | `src/retriever.py` |
| **Grounded Prompting** | Instructing the LLM to answer strictly from context and cite `[Source N]`. | `src/prompts.py` |
| **Idempotent Re-ingestion** | Deleting old chunks for a file before inserting updated chunks. | `src/pipeline.py` |
| **Dependency Injection** | Passing ABC interfaces into `RAGPipeline` so tests can swap real DB/LLM for fakes. | `src/pipeline.py`, `tests/test_pipeline.py` |

---

## 6. How to Set Up & Run It

### Step 1: Start PostgreSQL + pgvector

```bash
cd first
docker compose up -d
```

*(Already have PostgreSQL with `pgvector` elsewhere — e.g. Supabase, Neon, or local Postgres? Just set `DATABASE_URL` in `.env` and skip Docker.)*

### Step 2: Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Configure `.env`

```bash
cp .env.example .env
```

Edit `first/.env` and set your `GROQ_API_KEY` (from [Groq Console](https://console.groq.com/keys)).

---

## 7. CLI Commands & Examples

```bash
python main.py ingest
python main.py ingest --path /path/to/my_notes.pdf
python main.py ingest --reset

python main.py query "What are the core stages of a RAG pipeline?"
python main.py query "Why pair Groq with Hugging Face?" --stream --top-k 3 --threshold 0.2

python main.py chat --stream
python main.py status
python main.py reset
```

---

## 8. Using the Pipeline from Python Code

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline.from_settings(require_llm=True)
summary = pipeline.ingest("data/documents")
print(f"Indexed {summary.chunks_indexed} chunks (total: {summary.collection_count})")

response = pipeline.query("What benefits do Groq and Hugging Face provide?")
print(response.answer)
for i, src in enumerate(response.sources, start=1):
    print(f"[{i}] {src.chunk.metadata['source']} (score={src.score:.3f})")
```

---

## 9. Running the Offline Test Suite

```bash
pytest -v
```

---

## 10. How to Customize or Extend This Pipeline

1. **Try different embedding models:** Change `EMBEDDING_MODEL` in `.env`. If the dimension changes (e.g. `384` → `768`), drop the `rag_chunks` table (or set a new `PGVECTOR_TABLE`) and re-ingest.
2. **Add connection pooling:** Use `psycopg_pool.ConnectionPool` inside `PgVectorStore` for high-throughput production workloads.
3. **Add SQL metadata filtering:** Because metadata is stored in PostgreSQL `JSONB`, you can easily extend `query()` with `WHERE metadata->>'file_type' = 'pdf'`.
4. **Add a reranker:** Insert a cross-encoder step (`BAAI/bge-reranker-base`) after `Retriever.retrieve()`.
5. **Expose via FastAPI + Web UI:** See the sibling `first-api/` folder!

---

## 11. Troubleshooting & Next Steps

- **`connection refused` on port `5432`**: Run `docker compose up -d` inside `first/` (or verify `DATABASE_URL`).
- **`GROQ_API_KEY is not configured`**: Copy `.env.example` to `.env` and add your real key.
- **`Embedding dimension mismatch`**: Happens when switching `EMBEDDING_MODEL` to one with a different vector length. Drop/recreate the table (or change `PGVECTOR_TABLE`) and re-run `python main.py ingest`.
- **`I could not find relevant information...`**: Run `python main.py status` to verify `indexed_chunks > 0`, or try lowering `--threshold`.
