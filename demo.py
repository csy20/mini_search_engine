#!/usr/bin/env python3
"""Command-line demo for the mini search engine."""

from __future__ import annotations

import argparse
from pathlib import Path

from search_engine import DocumentSearchEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mini search engine demo that indexes a directory of documents."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Directory containing text, markdown, or HTML files to index.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Directory where the index is stored/loaded. If omitted, the index lives in memory only.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of documents to return for each query.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single query to run. If omitted, the program enters interactive mode.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the index even if persisted files exist.",
    )
    parser.add_argument(
        "--algorithm",
        choices=("tfidf", "bm25"),
        default="tfidf",
        help="Ranking algorithm to use.",
    )
    return parser.parse_args()


def ensure_index(engine: DocumentSearchEngine, args: argparse.Namespace) -> None:
    if args.index_dir and args.index_dir.exists() and not args.rebuild:
        engine.load(args.index_dir)
        if engine.algorithm != args.algorithm:
            print(
                f"Loaded existing index built with '{engine.algorithm}'. "
                f"Use --rebuild to regenerate with '{args.algorithm}'."
            )
        return

    engine.index_directory(args.data_dir)
    if args.index_dir:
        args.index_dir.mkdir(parents=True, exist_ok=True)
        engine.save(args.index_dir)


def run_query(engine: DocumentSearchEngine, query: str, top_k: int) -> None:
    results = engine.search(query, top_k=top_k)
    if not results:
        print("No matches found.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result.document.title} (score={result.score:.3f})")
        print(f"   Source: {result.document.source_path}")
        print(f"   Snippet: {result.snippet}\n")


def interactive_loop(engine: DocumentSearchEngine, top_k: int) -> None:
    print("Enter a search query (blank line to quit):")
    while True:
        try:
            query = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            return
        if not query:
            print("Goodbye!")
            return
        run_query(engine, query, top_k)


def main() -> None:
    args = parse_args()
    engine = DocumentSearchEngine(algorithm=args.algorithm)
    ensure_index(engine, args)

    if args.query:
        run_query(engine, args.query, args.top_k)
    else:
        interactive_loop(engine, args.top_k)


if __name__ == "__main__":
    main()
