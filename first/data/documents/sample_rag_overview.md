# Retrieval-Augmented Generation (RAG) Overview

Retrieval-Augmented Generation (RAG) is a pattern that enhances Large Language Model (LLM) responses by grounding them in external, up-to-date knowledge retrieved at query time. Instead of relying solely on parametric knowledge frozen during model training, a RAG system searches a vector index for relevant passages and supplies them as context to the LLM.

## Core Pipeline Stages

1. **Document Loading**: Ingest raw knowledge files such as Markdown, plain text, PDFs, JSON, or CSV exports while keeping metadata like source file names and page numbers.
2. **Text Chunking**: Split long documents into overlapping chunks so each vector represents a focused semantic unit without cutting important sentences in half.
3. **Embedding Generation**: Convert each text chunk into a dense numerical vector using a Hugging Face embedding model such as `BAAI/bge-small-en-v1.5`.
4. **Vector Indexing**: Persist chunk vectors, text, and metadata in PostgreSQL with `pgvector` using HNSW cosine similarity indexing.
5. **Retrieval**: Embed the incoming user question, search the vector index for the top-k closest chunks, filter out low-relevance matches, and deduplicate overlapping passages.
6. **Prompt Construction & Generation**: Format the retrieved passages with numbered source markers and send them to a fast LLM via the Groq API, instructing the model to answer strictly from the provided context and cite sources inline.

## Benefits of Using Groq and Hugging Face

- **Groq API** delivers ultra-low-latency LLM inference, making interactive RAG Q&A and streaming chat feel instantaneous.
- **Hugging Face Embeddings** offer strong open-weight retrieval models that can run locally for free with `sentence-transformers` (zero per-token embedding cost) or remotely through the Hugging Face Inference API.
- **Reduced Hallucinations**: Constraining the model to retrieved passages with explicit inline citations makes answers verifiable and easier to audit.
