#!/usr/bin/env python3
"""Minimal standard-library HTTP server providing a search UI."""

from __future__ import annotations

import argparse
import html
import socketserver
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import List
from urllib.parse import parse_qs, urlparse

from search_engine import DocumentSearchEngine, SearchResult

PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>Mini Search Engine</title>
    <style>
      body {{ font-family: Arial, sans-serif; margin: 2rem auto; max-width: 820px; color: #222; }}
      h1 {{ margin-bottom: 1rem; }}
      form {{ display: flex; gap: 0.5rem; margin-bottom: 1.5rem; }}
      input[type="text"] {{ flex: 1; padding: 0.6rem; font-size: 1rem; }}
      button {{ padding: 0.6rem 1.2rem; font-size: 1rem; cursor: pointer; }}
      .meta {{ color: #666; margin-bottom: 0.75rem; }}
      .result {{ padding: 1rem 0; border-bottom: 1px solid #eee; }}
      .result:last-child {{ border-bottom: none; }}
      .source {{ font-size: 0.85rem; color: #888; }}
      mark {{ background-color: #ffe599; }}
    </style>
  </head>
  <body>
    <h1>Mini Search Engine</h1>
    <div class="meta">
      Algorithm: <strong>{algorithm}</strong> · Top K: {top_k} · Indexed documents: {doc_count}
    </div>
    <form action="/" method="get">
      <input type="text" name="q" placeholder="Search documents…" value="{query}" autofocus />
      <button type="submit">Search</button>
    </form>
    {content}
  </body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a simple HTTP UI for the search engine.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Directory containing documents to index.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Directory used to persist the search index between runs.",
    )
    parser.add_argument(
        "--algorithm",
        choices=("tfidf", "bm25"),
        default="bm25",
        help="Ranking algorithm to use for queries.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of documents to return per query.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the index even if cached artifacts exist.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for the HTTP server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the HTTP server.")
    return parser.parse_args()


def format_results(results: List[SearchResult]) -> str:
    if not results:
        return '<div class="meta">No matches found.</div>'

    parts: List[str] = []
    for item in results:
        snippet_html = highlight_snippet(item.snippet)
        parts.append(
            '<div class="result">'
            f"<h2>{html.escape(item.document.title)}</h2>"
            f'<div class="source">{html.escape(item.document.source_path)}</div>'
            f"<div>{snippet_html}</div>"
            f'<div class="meta">Score: {item.score:.3f}</div>'
            "</div>"
        )
    return "\n".join(parts)


def highlight_snippet(snippet: str) -> str:
    escaped = html.escape(snippet)
    output = []
    inside_mark = False
    buffer = []

    for char in escaped:
        if char == "*":
            if inside_mark:
                output.append(f"<mark>{''.join(buffer)}</mark>")
                buffer.clear()
            else:
                if buffer:
                    output.append("".join(buffer))
                    buffer.clear()
            inside_mark = not inside_mark
        else:
            buffer.append(char)
    if buffer:
        content = "".join(buffer)
        output.append(f"<mark>{content}</mark>" if inside_mark else content)
    return "".join(output)


def render_page(
    *,
    algorithm: str,
    top_k: int,
    doc_count: int,
    query: str,
    results: List[SearchResult],
) -> str:
    if query:
        content = f'<div class="meta">{len(results)} result{"s" if len(results) != 1 else ""} for "{html.escape(query)}"</div>\n'
        content += format_results(results)
    else:
        content = '<div class="meta">Enter a query to search the indexed documents.</div>'

    return PAGE_TEMPLATE.format(
        algorithm=html.escape(algorithm),
        top_k=top_k,
        doc_count=doc_count,
        query=html.escape(query),
        content=content,
    )


def make_handler(engine: DocumentSearchEngine, top_k: int):
    class SearchRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path not in ("/", ""):
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0].strip()
            results = engine.search(query, top_k=top_k) if query else []
            body = render_page(
                algorithm=engine.algorithm,
                top_k=top_k,
                doc_count=engine.document_count,
                query=query,
                results=results,
            ).encode("utf-8")

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            sys.stdout.write(
                "[%s] %s - %s\n"
                % (time.strftime("%Y-%m-%d %H:%M:%S"), self.address_string(), format % args)
            )

    return SearchRequestHandler


def prepare_engine(
    *,
    data_dir: Path,
    algorithm: str,
    index_dir: Path | None,
    rebuild: bool,
) -> DocumentSearchEngine:
    engine = DocumentSearchEngine(algorithm=algorithm)
    if index_dir and index_dir.exists() and not rebuild:
        engine.load(index_dir)
        return engine

    engine.index_directory(data_dir)
    if index_dir:
        index_dir.mkdir(parents=True, exist_ok=True)
        engine.save(index_dir)
    return engine


def main() -> None:
    args = parse_args()
    engine = prepare_engine(
        data_dir=args.data_dir,
        algorithm=args.algorithm,
        index_dir=args.index_dir,
        rebuild=args.rebuild,
    )

    handler = make_handler(engine, args.top_k)
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(
            f"Serving search UI on http://{args.host}:{args.port} "
            f"(algorithm={engine.algorithm}, documents={engine.document_count})"
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping server...")
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    main()
