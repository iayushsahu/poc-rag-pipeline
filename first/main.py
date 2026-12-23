"""CLI entry point for the structured RAG pipeline (Groq + Hugging Face)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings
from src.pipeline import RAGPipeline
from src.schemas import RetrievalResult


def _print_sources(sources: list[RetrievalResult]) -> None:
    if not sources:
        return
    print("\nSources:")
    for idx, item in enumerate(sources, start=1):
        meta = item.chunk.metadata
        source = meta.get("source", "unknown")
        page = meta.get("page")
        location = f"{source}, p.{page}" if page is not None else str(source)
        snippet = " ".join(item.chunk.content.strip().split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        print(f"  [{idx}] {location} (score: {item.score:.3f})")
        print(f"      \"{snippet}\"")


def cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline.from_settings(require_llm=False)
    summary = pipeline.ingest(path=args.path, reset=args.reset)
    print("\nIngestion Summary:")
    print(f"  Files loaded     : {summary.files_loaded}")
    print(f"  Documents loaded : {summary.documents_loaded}")
    print(f"  Chunks indexed   : {summary.chunks_indexed}")
    print(f"  Total in store   : {summary.collection_count}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline.from_settings(require_llm=True)

    if args.stream:
        sources, token_stream = pipeline.stream_query(
            args.question,
            top_k=args.top_k,
            score_threshold=args.threshold,
        )
        print("\nAnswer:")
        for token in token_stream:
            print(token, end="", flush=True)
        print()
        if args.show_sources:
            _print_sources(sources)
        return 0

    response = pipeline.query(
        args.question,
        top_k=args.top_k,
        score_threshold=args.threshold,
    )
    print("\nAnswer:")
    print(response.answer)
    if args.show_sources:
        _print_sources(response.sources)
    if response.usage:
        print(
            f"\nTokens: prompt={response.usage.get('prompt_tokens', 0)}, "
            f"completion={response.usage.get('completion_tokens', 0)}, "
            f"total={response.usage.get('total_tokens', 0)} | model={response.model}"
        )
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline.from_settings(require_llm=True)
    history: list[dict[str, str]] = []
    max_turns = max(args.max_history, 0)

    print("Interactive RAG Chat (type 'exit' or 'quit' to stop)\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        history_window = history[-(max_turns * 2) :] if max_turns > 0 else None

        if args.stream:
            sources, token_stream = pipeline.stream_query(
                question,
                top_k=args.top_k,
                score_threshold=args.threshold,
                chat_history=history_window,
            )
            print("Assistant: ", end="", flush=True)
            chunks: list[str] = []
            for token in token_stream:
                chunks.append(token)
                print(token, end="", flush=True)
            print()
            answer = "".join(chunks).strip()
        else:
            response = pipeline.query(
                question,
                top_k=args.top_k,
                score_threshold=args.threshold,
                chat_history=history_window,
            )
            sources = response.sources
            answer = response.answer
            print(f"Assistant: {answer}")

        if args.show_sources:
            _print_sources(sources)
        print()

        if sources:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})

    return 0


def cmd_status(_: argparse.Namespace) -> int:
    settings = get_settings()
    pipeline = RAGPipeline.from_settings(settings, require_llm=False)
    info = pipeline.status()
    print("\nPipeline Status:")
    for key, value in info.items():
        print(f"  {key:<18}: {value}")
    return 0


def cmd_reset(_: argparse.Namespace) -> int:
    pipeline = RAGPipeline.from_settings(require_llm=False)
    pipeline.reset()
    print("Vector store collection has been cleared.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Structured RAG pipeline using Groq API and Hugging Face embeddings."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load, chunk, embed, and index documents.")
    ingest_parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="File or directory to ingest (defaults to DOCUMENTS_DIR from .env).",
    )
    ingest_parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear the vector store before ingesting.",
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    query_parser = subparsers.add_parser("query", help="Ask a single question against indexed docs.")
    query_parser.add_argument("question", type=str, help="Question to ask.")
    query_parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    query_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum cosine similarity score (0.0 - 1.0).",
    )
    query_parser.add_argument("--stream", action="store_true", help="Stream tokens as generated.")
    query_parser.add_argument(
        "--no-sources",
        dest="show_sources",
        action="store_false",
        help="Hide retrieved source citations.",
    )
    query_parser.set_defaults(func=cmd_query, show_sources=True)

    chat_parser = subparsers.add_parser("chat", help="Start an interactive multi-turn RAG session.")
    chat_parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    chat_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum cosine similarity score (0.0 - 1.0).",
    )
    chat_parser.add_argument("--max-history", type=int, default=4, help="Previous turns to keep.")
    chat_parser.add_argument("--stream", action="store_true", help="Stream tokens as generated.")
    chat_parser.add_argument(
        "--no-sources",
        dest="show_sources",
        action="store_false",
        help="Hide retrieved source citations.",
    )
    chat_parser.set_defaults(func=cmd_chat, show_sources=True)

    status_parser = subparsers.add_parser("status", help="Display configuration and index count.")
    status_parser.set_defaults(func=cmd_status)

    reset_parser = subparsers.add_parser("reset", help="Delete all indexed vectors from pgvector.")
    reset_parser.set_defaults(func=cmd_reset)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
