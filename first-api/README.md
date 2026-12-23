# First API — FastAPI + Web Frontend for RAG (Groq + Hugging Face + pgvector)

`first-api/` extends `first/` by wrapping the structured RAG pipeline in a **FastAPI REST & SSE streaming backend** and serving a clean **document upload & Q&A web interface** (Vanilla HTML/CSS/JS — no Node.js build step required).

---

## What's Inside

```text
first-api/
├── .env.example                    # Config for Groq, Hugging Face & PostgreSQL pgvector
├── docker-compose.yml              # Local PostgreSQL 16 + pgvector container
├── requirements.txt                # Includes FastAPI, Uvicorn, python-multipart, psycopg, pgvector
├── pyproject.toml
├── api.py                          # FastAPI server (REST API + SSE streaming + serves frontend)
├── main.py                         # Original CLI from first/ (still works!)
├── data/
│   └── documents/
│       └── sample_rag_overview.md  # Sample document ready to test
├── frontend/
│   ├── index.html                  # Two-pane workspace (knowledge base sidebar + Q&A canvas)
│   ├── styles.css                  # Warm editorial light theme design system
│   └── app.js                      # Upload, delete, re-index, retrieval controls & SSE streaming
├── src/
│   ├── api_schemas.py              # Pydantic request/response models for FastAPI
│   ├── config.py                   # Typed settings (Pydantic Settings)
│   ├── vector_store.py             # PostgreSQL + pgvector backend (HNSW cosine index)
│   ├── pipeline.py                 # RAGPipeline orchestrator
│   └── ...                         # All core modules cloned from first/
└── tests/
    ├── test_pipeline.py            # Offline unit & integration tests for RAG core
    └── test_api.py                 # Offline FastAPI endpoint tests via TestClient
```

---

## API Endpoints

Open interactive Swagger docs anytime at **`http://localhost:8000/docs`**.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serves the web frontend (`frontend/index.html`) |
| `GET` | `/api/health` | Simple health check (`{"status": "ok"}`) |
| `GET` | `/api/status` | Models, `vector_store` (`pgvector`), table name, chunk/doc counts, key configured flag |
| `GET` | `/api/documents` | Lists uploaded files on disk and total indexed chunk count |
| `POST` | `/api/documents/upload` | Multi-file upload (`multipart/form-data`, field `files`) — saves & indexes immediately |
| `DELETE` | `/api/documents/{filename}` | Deletes the file and removes its chunks from pgvector |
| `POST` | `/api/ingest` | Re-indexes all files in `data/documents` (`{"reset": false}`) |
| `POST` | `/api/retrieve` | Retrieval-only search (returns chunks + cosine scores without calling Groq) |
| `POST` | `/api/query` | Full RAG Q&A returning answer, numbered sources, model & token usage |
| `POST` | `/api/query/stream` | **SSE streaming** (`event: sources`, `event: token`, `event: done`, `event: error`) |
| `POST` | `/api/reset` | Clears all vectors in the current pgvector collection |

---

## Quick Start

### 1. Start PostgreSQL + pgvector

```bash
cd first-api
docker compose up -d
```

### 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure `.env`

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` inside `first-api/.env` (and update `DATABASE_URL` if you use an external PostgreSQL + pgvector instance).

### 4. Run the FastAPI server

```bash
uvicorn api:app --reload --port 8000
```

Then open:
- **Web App**: [http://localhost:8000](http://localhost:8000)
- **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Frontend Features

- **Drag-and-drop multi-file upload** (`.pdf`, `.md`, `.txt`, `.json`, `.csv`, max 25 MB per file) with automatic pgvector indexing.
- **Knowledge base manager**: see every uploaded file with type badges, sizes, delete buttons, and one-click **Re-index**.
- **Retrieval controls**: adjust `Top-K`, `Min relevance`, and toggle **SSE streaming**.
- **Ask (RAG) vs Search Only** mode toggle so you can inspect raw pgvector retrieval scores without calling Groq.
- **Clickable inline citations** (`[1]`, `[2]`, …) that expand and highlight the exact source snippet retrieved from PostgreSQL.
- **Stop button** powered by `AbortController` to cancel streaming mid-response.
- **Responsive layout** with collapsible knowledge base drawer on mobile.

---

## Security & Robustness Notes

- Upload filenames are sanitized with `Path(name).name` and verified with `.is_relative_to(docs_dir)` to prevent path traversal.
- Unsupported file types and empty files return `400`; oversized files (> 25 MB) return `413`.
- Synchronous ingestion runs via FastAPI's `run_in_threadpool` so the async event loop stays responsive.
- `pgvector_table` is strictly regex-validated and quoted with `psycopg.sql.Identifier`.
- `GROQ_API_KEY` is never returned by `/api/status` (only a boolean `groq_configured`).

---

## Running Tests

Both the core RAG tests and all FastAPI endpoint tests run completely offline using dependency overrides and in-memory fakes:

```bash
pytest -v
```
