# Mini Search Engine

Python-based document search engine that indexes local text, Markdown, or HTML files and surfaces relevant snippets using either TF–IDF cosine similarity or BM25 ranking.

## Features
- Cleans and indexes documents from a directory (default `data/`).
- Supports TF–IDF or BM25 ranking with stop word removal and configurable n-grams.
- Returns ranked results with simple term highlighting and source paths.
- Persists search indices for faster subsequent runs.
- Provides both a CLI demo and a zero-dependency HTTP UI.

## Getting Started
```bash
python3 -m venv .venv  # optional; if unavailable, skip to pip step
source .venv/bin/activate
pip install -r requirements.txt
```

If virtual environments are unavailable on your system, you can install the dependencies user-wide instead:
```bash
python3 -m pip install --user -r requirements.txt
```

## Usage
Index the bundled sample documents and run a single query:
```bash
python3 demo.py --query "distributed systems"
```

Persist the index to disk for reuse:
```bash
python3 demo.py --index-dir ./index-cache --query "natural language"
```

Select BM25 ranking explicitly:
```bash
python3 demo.py --algorithm bm25 --query "machine learning"
```

Enter interactive search:
```bash
python3 demo.py
```

Rebuild the index even if cached:
```bash
python3 demo.py --index-dir ./index-cache --rebuild
```

### Custom Documents
Place `.txt`, `.md`, or `.html` files under a directory (e.g., `my_docs/`) and point the demo at it:
```bash
python3 demo.py --data-dir my_docs --query "my topic"
```

### Web UI
Launch a lightweight HTTP server that exposes a search page (default port 8000):
```bash
python3 web_app.py --algorithm bm25 --top-k 5
```

Visit `http://127.0.0.1:8000/?q=distributed+systems` in your browser to try it out. The server uses only the Python standard library so it works in restricted environments.

## Project Layout
- `data/`: Sample documents used for the demo.
- `search_engine/engine.py`: Core indexing and query implementation.
- `demo.py`: CLI entry point.
- `web_app.py`: Standard-library HTTP UI for interactive search.
- `requirements.txt`: Python dependencies.

## Next Ideas
1. Integrate dense vector embeddings or transformer-based retrievers.
2. Add pagination, result caching, or query analytics.
3. Augment preprocessing (lemmatization, synonyms, metadata filtering).
