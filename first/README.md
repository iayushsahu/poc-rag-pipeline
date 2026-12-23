# First RAG Pipeline — Complete Guide (Groq API + Hugging Face Embeddings)

Welcome! This README is written to **teach you everything built inside `first/`** — what Retrieval-Augmented Generation (RAG) is, why this project is structured the way it is, how every single file works under the hood, and how to run, extend, and test it.

---

## Table of Contents

1. [What Is RAG (and Why Do We Need It)?](#1-what-is-rag-and-why-do-we-need-it)
2. [How the Pipeline Works (End-to-End Flow)](#2-how-the-pipeline-works-end-to-end-flow)
3. [Folder Structure at a Glance](#3-folder-structure-at-a-glance)
4. [File-by-File Deep Dive (What Every File Teaches & Does)](#4-file-by-file-deep-dive-what-every-file-teaches--does)
   - [Configuration & Packaging Files](#configuration--packaging-files)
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

1. **Indexing (offline / ingestion):** Read your documents, split them into small searchable chunks, convert each chunk into a numeric vector (**embedding**), and save them in a **vector database** (here: **ChromaDB**).
2. **Querying (online / answering):** When a user asks a question, convert the question into a vector too, find the closest matching chunks, paste those chunks into the LLM prompt as context, and ask the **Groq LLM** to answer **strictly using that context** with inline citations like `[Source 1]`.

Why **Groq + Hugging Face Embeddings**?
- **Groq API** gives ultra-fast LLM inference, so answers and streamed tokens come back almost instantly.
- **Hugging Face embeddings** (`BAAI/bge-small-en-v1.5` by default) are free, open-weight, strong for retrieval, and can run **locally** via `sentence-transformers` (zero per-token cost, no HF token required) or remotely via the **Hugging Face Inference API**.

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
  ChromaVectorStore     (src/vector_store.py)  -> persisted to disk (data/vector_store/)


PHASE 2: QUERYING (python main.py query / chat)
===============================================
[User Question]
       |
       v
  EmbeddingProvider     (src/embeddings.py)    -> query vector (with BGE query prefix)
       |
       v
  Retriever             (src/retriever.py)     -> top-k search, score threshold, deduplication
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
├── .env.example                    # Template for API keys and pipeline settings
├── .gitignore                      # Keeps secrets, venvs, caches & vector DB out of Git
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
│   ├── vector_store.py             # VectorStore interface + persistent ChromaDB backend
│   ├── retriever.py                # Top-k similarity search + filtering + deduplication
│   ├── prompts.py                  # Grounded system prompt & citation formatter
│   ├── llm.py                      # Groq SDK wrapper (generate + stream)
│   └── pipeline.py                 # RAGPipeline orchestrator connecting every stage
└── tests/
    ├── __init__.py
    └── test_pipeline.py            # 9 offline unit & integration tests using fakes
```

**Design principle:** Notice that *every single RAG stage lives in its own small file*. That makes it easy to read, debug, learn one concept at a time, and swap out pieces (e.g., replace ChromaDB with Qdrant, or Groq with another LLM) without rewriting the rest of the app.

---

## 4. File-by-File Deep Dive (What Every File Teaches & Does)

### Configuration & Packaging Files

#### `.env.example`
- **Purpose:** Documents every environment variable the pipeline reads, with safe defaults and helpful comments.
- **What it teaches:** Never hardcode API keys in Python or commit `.env` to Git. Copy `.env.example` to `.env` and fill in secrets locally.
- **Notable settings:**
  - `GROQ_API_KEY`: Your secret key from Groq Console.
  - `GROQ_MODEL`: Defaults to `openai/gpt-oss-20b` (fast production model). You can also switch to `openai/gpt-oss-120b` for heavier reasoning.
  - `EMBEDDING_BACKEND`: `local` (runs `sentence-transformers` on your machine) or `api` (calls Hugging Face Inference API using `HF_TOKEN`).
  - `CHUNK_SIZE` / `CHUNK_OVERLAP`: Control how documents are sliced (`800` / `150` characters by default).
  - `TOP_K` / `SCORE_THRESHOLD`: Control how many chunks are retrieved and how strict relevance filtering is.

#### `.gitignore`
- **Purpose:** Prevents Git from tracking `.env`, virtual environments (`.venv/`), Python bytecode (`__pycache__/`), `.pytest_cache/`, and local ChromaDB files (`data/vector_store/`).
- **What it teaches:** Secrets and generated binary index files belong on the machine running the app, not in source control.

#### `requirements.txt` & `pyproject.toml`
- **Purpose:**
  - `requirements.txt` lists runtime and test packages (`groq`, `sentence-transformers`, `huggingface-hub`, `chromadb`, `pypdf`, `pydantic`, `pydantic-settings`, `python-dotenv`, `pytest`).
  - `pyproject.toml` defines Python project metadata (`requires-python = ">=3.10"`) and configures `pytest` (`pythonpath = ["."]`, `testpaths = ["tests"]`) so `pytest` finds `src/` cleanly without manual path hacks.

---

### Core Pipeline Modules (`src/`)

#### `src/__init__.py`
- Exposes the main classes (`RAGPipeline`, `Settings`, `get_settings`, `Document`, `Chunk`, `RetrievalResult`, `IngestionSummary`, `RAGResponse`) so callers can import cleanly from `src`.

#### `src/config.py`
- **What it does:** Defines a `Settings` class using **Pydantic Settings** (`BaseSettings`) that automatically reads environment variables and `first/.env`.
- **Key details worth learning:**
  - `BASE_DIR = Path(__file__).resolve().parent.parent` anchors `.env`, `data/documents`, and `data/vector_store` to the `first/` folder — so the app behaves the same whether you run `python main.py` from inside `first/` or `python first/main.py` from the repo root.
  - `validate_and_resolve_paths()` fails fast if `chunk_overlap >= chunk_size` (which would cause useless/broken chunking).
  - `require_groq_api_key()` gives a clear, actionable error message if the key is missing or still set to the placeholder string. Notably, `ingest`, `status`, and `reset` do **not** require a Groq key — only `query` and `chat` do.
  - `@lru_cache(maxsize=1)` on `get_settings()` avoids re-parsing `.env` repeatedly.

#### `src/schemas.py`
- **What it does:** Defines the typed `@dataclass(slots=True)` contracts passed from one stage to the next:
  - `Document(content, metadata)` — one raw file (or one page of a PDF).
  - `Chunk(chunk_id, content, metadata)` — one split piece ready to embed and index.
  - `RetrievalResult(chunk, score)` — one retrieved chunk paired with its cosine similarity score (`0.0` to `1.0`).
  - `IngestionSummary(files_loaded, documents_loaded, chunks_indexed, collection_count)` — stats returned after `ingest()`.
  - `RAGResponse(question, answer, sources, model, usage)` — final structured output returned by `query()`.
- **What it teaches:** Using typed schemas instead of raw dicts prevents key-typo bugs and documents the exact shape of data moving through your pipeline. `slots=True` also makes dataclass instances slightly faster and leaner in memory.

#### `src/logger.py`
- **What it does:** Provides `get_logger(name, level)` returning a consistently formatted stdout logger (`timestamp | LEVEL | module | message`).
- **Key detail:** Checks `if not logger.handlers:` so importing or calling `get_logger()` multiple times never prints duplicate log lines.

#### `src/loaders.py`
- **What it does:** `DocumentLoader` loads either a single file or recursively walks a directory (`rglob("*")`), converting supported formats into `list[Document]`:
  - `.txt`, `.md` → plain UTF-8 text (`errors="replace"` avoids crashes on stray bad bytes).
  - `.pdf` → uses `pypdf.PdfReader` and creates **one `Document` per page**, attaching `"page": page_num` to metadata so answers can cite the exact PDF page!
  - `.json` → parses JSON and pretty-prints it with `json.dumps(..., indent=2)` so structure stays readable for the LLM.
  - `.csv` → converts each row with `csv.DictReader` into `"column: value | column: value"` lines, which embed much better than raw comma-separated strings.
- **What it teaches:**
  - Every `Document` carries consistent metadata: `source` (relative path), `file_name`, `file_type` (and `page` for PDFs).
  - Empty files/pages and unsupported extensions (like `.bin` or images) are handled safely.
  - `pypdf` is imported **lazily** inside `_load_pdf()` so the rest of the module stays lightweight.

#### `src/chunker.py`
- **What it does:** `RecursiveTextChunker` splits long documents into smaller overlapping `Chunk` objects.
- **How recursive splitting works:**
  1. Tries splitting on the coarsest natural boundary first: `"\n\n"` (paragraphs).
  2. If a paragraph is still larger than `chunk_size`, splits on `"\n"` (lines), then `". "` (sentences), then `" "` (words), and finally hard character slicing `""` as a last resort.
  3. Merges adjacent small pieces back together up to `chunk_size` so chunks aren't unnecessarily tiny.
  4. Carries over the last `chunk_overlap` characters of the previous chunk into the next chunk so context spanning a boundary isn't lost.
- **Deterministic chunk IDs:** `_build_chunk_id()` creates `chunk_<index>_<sha256[:16]>` from `(source, page, index, text)`. Re-running on unchanged text produces reproducible IDs.
- **Metadata enrichment:** Adds `chunk_index`, `total_chunks`, and `char_count` to every chunk's metadata while preserving `source` and `page`.

#### `src/embeddings.py`
- **What it does:** Defines an abstract `EmbeddingProvider` base class (`ABC`) with two concrete Hugging Face implementations plus a factory function `create_embedding_provider(settings)`:
  1. `HuggingFaceLocalEmbeddings`:
     - Uses `sentence_transformers.SentenceTransformer` (lazy-loaded on first use so CLI `--help` and tests stay instant).
     - Calls `encode(..., normalize_embeddings=True)` so every vector has length `1.0` (unit vectors make cosine similarity exact and fast).
     - **Important BGE detail:** When using `BAAI/bge-*` models, `embed_query()` automatically prepends the recommended retrieval instruction: `"Represent this sentence for searching relevant passages: ..."`. Documents are embedded *without* that prefix, matching how BGE models were trained.
  2. `HuggingFaceAPIEmbeddings`:
     - Uses `huggingface_hub.InferenceClient.feature_extraction(...)` for zero-local-GPU / low-RAM environments.
     - Fails clearly if `HF_TOKEN` is missing.
     - Includes `_coerce_vector()` which handles both 1D sentence vectors and 2D token-level embeddings (by **mean-pooling** across tokens and **L2-normalizing** the result).
- **What it teaches:** Defining `EmbeddingProvider` as an ABC lets `Retriever`, `RAGPipeline`, and unit tests work identically against local models, remote APIs, or fake test embedders.

#### `src/vector_store.py`
- **What it does:** Defines the `VectorStore` ABC and a persistent `ChromaVectorStore` implementation using `chromadb.PersistentClient`.
- **Key details worth learning:**
  - Collection is created with `metadata={"hnsw:space": "cosine"}` so Chroma indexes vectors using cosine distance (`0.0` = identical, `2.0` = opposite).
  - On `query()`, Chroma returns `distance`, which we convert to intuitive similarity: `similarity = max(0.0, min(1.0, 1.0 - float(distance)))`.
  - `_sanitize_metadata()` converts any non-scalar metadata values to strings because ChromaDB only permits `str | int | float | bool | None`.
  - Handles edge cases: empty collection returns `[]` without error, and `n_results` is clamped to `min(top_k, total)`.
  - `delete_by_source(source)` lets the pipeline cleanly replace stale chunks whenever a document is edited and re-ingested!

#### `src/retriever.py`
- **What it does:** `Retriever` sits between the vector store and prompt builder. Given a question:
  1. Embeds the query via `EmbeddingProvider.embed_query()`.
  2. Requests extra candidates (`max(limit * 2, limit)`) from `VectorStore.query()`.
  3. Drops any match with `score < score_threshold`.
  4. **Deduplicates** identical text chunks (normalizing whitespace and case) so the LLM doesn't waste context window tokens reading the same paragraph twice.
  5. Stops once `top_k` unique results are collected.
- **What it teaches:** Good retrieval isn't just "grab top 4 rows" — thresholding prevents feeding garbage context to the LLM, and deduplication keeps citations clean.

#### `src/prompts.py`
- **What it does:** Holds `SYSTEM_PROMPT`, `format_context()`, and `build_rag_messages()`.
- **How it reduces hallucinations:**
  - Tells the LLM to answer **strictly** from the retrieved context and admit when it doesn't know.
  - Formats each chunk with a numbered tag, location, and relevance score:
    ```text
    [Source 1] (sample_rag_overview.md | relevance: 0.742)
    ...chunk text...
    ```
  - Instructs the LLM to cite inline using `[Source 1]`, `[Source 1, Source 2]`, etc.
  - Supports optional `chat_history` so multi-turn `chat` works smoothly while keeping grounding instructions at the top in the `system` message.

#### `src/llm.py`
- **What it does:** Defines the `LLMClient` ABC, `LLMResult` dataclass, and `GroqLLMClient` backed by the official `groq` Python SDK.
- **Two modes:**
  - `generate(messages)` → returns a full `LLMResult(content, model, usage)` including `prompt_tokens`, `completion_tokens`, and `total_tokens`.
  - `stream(messages)` → sets `stream=True` and yields text tokens as soon as Groq produces them (great UX for CLI chat and web UIs).
- **Lazy SDK import:** `from groq import Groq` happens inside `_get_client()`, keeping tests fast and dependency errors clear.

#### `src/pipeline.py`
- **What it does:** `RAGPipeline` is the **facade / orchestrator** that connects all stages into one clean API:
  - `RAGPipeline.from_settings(settings, require_llm=False)` wires together real implementations from `.env`.
  - `ingest(path=None, reset=False)`:
    - Optionally wipes the store if `reset=True`.
    - Loads documents from `path` (or default `DOCUMENTS_DIR`).
    - Deletes old chunks for each re-ingested `source` so edits never leave duplicate stale chunks behind.
    - Chunks → embeds → upserts into ChromaDB → returns `IngestionSummary`.
  - `retrieve(question, top_k=None, score_threshold=None)` runs vector search only (useful for debugging retrieval quality before calling Groq!).
  - `query(question, ...)` runs retrieve → **short-circuits with `NO_CONTEXT_MESSAGE` if nothing passes threshold** (saving tokens and preventing hallucinations!) → builds prompt → calls Groq → returns `RAGResponse`.
  - `stream_query(question, ...)` returns `(sources, token_iterator)` so callers can print tokens live and display citations right after.
  - `status()` returns active models, directories, chunking config, and current vector count.
  - `reset()` clears the ChromaDB collection.
- **What it teaches:** **Dependency Injection!** Because `RAGPipeline.__init__()` accepts its collaborators (`loader`, `chunker`, `embeddings`, `vector_store`, `retriever`, `llm`) as arguments, testing the entire pipeline end-to-end requires zero network calls or API keys.

---

### Entry Point, Sample Data & Tests

#### `main.py`
- **What it does:** Clean `argparse` CLI wrapping `RAGPipeline` with 5 subcommands:
  - `ingest` (`--path`, `--reset`)
  - `query` (`question`, `--top-k`, `--threshold`, `--stream`, `--no-sources`)
  - `chat` (interactive loop keeping a rolling `--max-history` window of conversation turns; only appends turns that had retrieved sources)
  - `status`
  - `reset`
- Also adds `first/` (`ROOT_DIR`) to `sys.path` so you can run `python first/main.py ...` from anywhere without import errors.

#### `data/documents/sample_rag_overview.md`
- A small, well-written Markdown overview of RAG, Groq, and Hugging Face so you can test `ingest` and `query` immediately without hunting for your own files first.

#### `tests/test_pipeline.py`
- Contains **9 offline unit and integration tests** using lightweight in-memory fakes (`FakeEmbeddings`, `InMemoryVectorStore`, `FakeLLM`):
  1. `test_settings_validation_rejects_bad_overlap` — validates `chunk_overlap < chunk_size`.
  2. `test_settings_require_groq_key` — ensures placeholder keys are caught.
  3. `test_hf_api_embeddings_requires_token` — ensures API backend enforces `HF_TOKEN`.
  4. `test_coerce_vector_pools_2d_and_normalizes` — verifies token mean-pooling & L2 unit normalization.
  5. `test_document_loader_supports_multiple_formats` — tests `.md`, `.json`, `.csv`, ignores `.bin` and empty `.txt`.
  6. `test_chunker_splits_with_overlap_and_metadata` — verifies chunk size limits, metadata propagation, and unique IDs.
  7. `test_retriever_deduplicates_and_applies_threshold` — confirms duplicate content is collapsed and irrelevant items are filtered out.
  8. `test_prompts_format_sources_and_messages` — checks `[Source N]` formatting, PDF page labels, and history insertion.
  9. `test_pipeline_end_to_end_ingest_query_reingest_and_stream` — exercises ingest, updating & re-ingesting the same file without duplicates, grounded query, out-of-domain short-circuit (no LLM call), streaming, status, and reset.

---

## 5. Key Concepts Explained Simply

| Concept | Simple Explanation | Where It Lives |
| --- | --- | --- |
| **Chunking & Overlap** | Cutting long text into bite-sized pieces with a small repeated tail so meaning isn't sliced across boundaries. | `src/chunker.py` |
| **Embedding** | Turning text into a list of numbers (a vector) where similar meanings sit close together in space. | `src/embeddings.py` |
| **L2 Normalization** | Scaling every vector to length `1.0` so angle/direction alone measures similarity. | `src/embeddings.py` |
| **Cosine Similarity** | A score from `0.0` (unrelated) to `1.0` (same direction/meaning). Computed as `1 - cosine_distance` from ChromaDB. | `src/vector_store.py` |
| **Score Threshold** | Minimum similarity required to trust a chunk. Stops irrelevant text from confusing the LLM. | `src/retriever.py` |
| **Grounded Prompting** | Forcing the LLM to answer *only* from retrieved passages and cite `[Source N]`. | `src/prompts.py` |
| **Idempotent Re-ingestion** | Deleting a file's previous chunks before adding its new ones so re-running `ingest` doesn't duplicate data. | `src/pipeline.py` |
| **Streaming** | Printing tokens as soon as Groq generates them instead of waiting for the whole answer. | `src/llm.py`, `main.py` |
| **Dependency Injection** | Passing interfaces (ABCs) into `RAGPipeline` so real services can be swapped for fakes in tests. | `src/pipeline.py`, `tests/test_pipeline.py` |

---

## 6. How to Set Up & Run It

### Step 1: Move into `first/` and create a virtual environment

```bash
cd first
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Configure your `.env`

```bash
cp .env.example .env
```

Edit `first/.env` and set your Groq API key (get one free at [Groq Console](https://console.groq.com/keys)):

```env
GROQ_API_KEY=gsk_your_actual_key_here
```

> **Note:** On the first run of `ingest` or `query` with `EMBEDDING_BACKEND=local`, `sentence-transformers` downloads `BAAI/bge-small-en-v1.5` (~130 MB) once and caches it locally. No Hugging Face token is needed.
> If you prefer not to download a model locally, set `EMBEDDING_BACKEND=api` and add `HF_TOKEN=hf_...` in `.env`.

---

## 7. CLI Commands & Examples

### Ingest documents

Drop any `.txt`, `.md`, `.pdf`, `.json`, or `.csv` files into `first/data/documents/` (a sample file is already there), then run:

```bash
python main.py ingest
```

Ingest a different file or folder, or wipe the database first:

```bash
python main.py ingest --path /path/to/my_notes.pdf
python main.py ingest --reset
```

### Ask a single question

```bash
python main.py query "What are the core stages of a RAG pipeline?"
```

Stream the answer live, tweak retrieval count/threshold, or hide printed sources:

```bash
python main.py query "Why use Groq with Hugging Face embeddings?" --stream --top-k 3 --threshold 0.2
python main.py query "Summarize RAG benefits." --no-sources
```

### Interactive multi-turn chat

```bash
python main.py chat --stream
```

Type `exit` or `quit` (or press `Ctrl+C`) to leave the chat.

### Check index status or clear everything

```bash
python main.py status
python main.py reset
```

---

## 8. Using the Pipeline from Python Code

```python
from src.pipeline import RAGPipeline

# Build pipeline from first/.env
pipeline = RAGPipeline.from_settings(require_llm=True)

# 1. Index documents
summary = pipeline.ingest("data/documents")
print(f"Indexed {summary.chunks_indexed} chunks (total: {summary.collection_count})")

# 2. Debug retrieval only (no Groq call)
hits = pipeline.retrieve("How does chunking work?", top_k=3)
for hit in hits:
    print(hit.chunk.metadata["source"], f"{hit.score:.3f}", hit.chunk.content[:80])

# 3. Ask a grounded question
response = pipeline.query("What benefits do Groq and Hugging Face provide?")
print("\nAnswer:", response.answer)
print("Token usage:", response.usage)
for i, src in enumerate(response.sources, start=1):
    print(f"[{i}] {src.chunk.metadata['source']} (score={src.score:.3f})")

# 4. Stream an answer token by token
sources, token_stream = pipeline.stream_query("What is RAG?")
for token in token_stream:
    print(token, end="", flush=True)
print()
```

---

## 9. Running the Offline Test Suite

From inside `first/`:

```bash
pytest -v
```

All 9 tests run in under a second with **no internet, no GPU, and no API key**.

---

## 10. How to Customize or Extend This Pipeline

Because every stage is modular, here are great next experiments to learn more:

1. **Try different embedding models:** Change `EMBEDDING_MODEL` in `.env` (e.g. `sentence-transformers/all-MiniLM-L6-v2` or `BAAI/bge-base-en-v1.5`). *Important: run `python main.py reset && python main.py ingest` after changing embedding models so vector dimensions match!*
2. **Try a larger Groq model:** Switch `GROQ_MODEL=openai/gpt-oss-120b` for deeper reasoning.
3. **Tune chunking:** Test `CHUNK_SIZE=400, CHUNK_OVERLAP=80` vs `CHUNK_SIZE=1200, CHUNK_OVERLAP=200` and compare scores using `pipeline.retrieve(...)`.
4. **Add reranking:** Add a `src/reranker.py` step using a Hugging Face cross-encoder (`BAAI/bge-reranker-base`) after `Retriever.retrieve()` for even higher precision.
5. **Swap the vector database:** Implement a new subclass of `VectorStore` (e.g., FAISS, Qdrant, or pgvector) without changing `Retriever`, `prompts.py`, or `RAGPipeline`.
6. **Add a FastAPI / Streamlit UI:** Import `RAGPipeline.from_settings(require_llm=True)` and expose `ingest()` and `query()` / `stream_query()` as API endpoints or a chat interface.

---

## 11. Troubleshooting & Next Steps

- **`GROQ_API_KEY is not configured`**: Copy `.env.example` to `.env` inside `first/` and paste your real key.
- **`I could not find relevant information...`**:
  - Run `python main.py status` to confirm `indexed_chunks > 0` (did you run `python main.py ingest`?).
  - Lower `--threshold` (e.g., `--threshold 0.1`) to inspect lower-scoring matches.
  - Check what `pipeline.retrieve(question)` returns to verify your documents actually mention the topic.
- **Dimension mismatch error in ChromaDB**: Happens if you switch `EMBEDDING_MODEL` to one with a different vector size without resetting. Run `python main.py reset && python main.py ingest`.
- **Groq model deprecated error**: Check [Groq Supported Models](https://console.groq.com/docs/models) and update `GROQ_MODEL` in `.env`.
