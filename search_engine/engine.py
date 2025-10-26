from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    source_path: str


@dataclass
class SearchResult:
    document: Document
    score: float
    snippet: str


def clean_text(raw_text: str) -> str:
    """Remove simple HTML tags, unescape entities, and normalize whitespace."""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_documents(
    directory: Path | str,
    allowed_extensions: Sequence[str] = (".txt", ".md", ".html", ".htm"),
) -> List[Document]:
    """Load and clean documents from a directory tree."""
    base_path = Path(directory)
    if not base_path.exists():
        raise FileNotFoundError(f"Directory not found: {base_path}")

    documents: List[Document] = []
    doc_index = 0
    for file_path in sorted(base_path.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in allowed_extensions:
            continue
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_text(text)
        if not cleaned:
            continue
        title = file_path.stem.replace("_", " ").replace("-", " ").strip() or str(
            file_path.name
        )
        documents.append(
            Document(
                doc_id=str(doc_index),
                title=title,
                content=cleaned,
                source_path=str(file_path),
            )
        )
        doc_index += 1

    if not documents:
        raise ValueError(
            f"No documents with extensions {allowed_extensions} found under {base_path}"
        )

    return documents


class DocumentSearchEngine:
    """Search engine with configurable TF-IDF or BM25 ranking."""

    def __init__(
        self,
        *,
        stop_words: Optional[str] = "english",
        max_features: Optional[int] = 5000,
        ngram_range: tuple[int, int] = (1, 2),
        algorithm: str = "tfidf",
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        if algorithm not in {"tfidf", "bm25"}:
            raise ValueError("algorithm must be 'tfidf' or 'bm25'")

        self.stop_words = stop_words
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.algorithm = algorithm
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self._vectorizer: Optional[CountVectorizer | TfidfVectorizer] = None
        self._doc_matrix: Optional[sparse.csr_matrix] = None
        self._bm25_idf: Optional[np.ndarray] = None
        self._bm25_doc_len: Optional[np.ndarray] = None
        self._bm25_avgdl: Optional[float] = None
        self._documents: list[Document] = []

    @property
    def is_ready(self) -> bool:
        if not self._documents:
            return False
        if self.algorithm == "tfidf":
            return self._vectorizer is not None and self._doc_matrix is not None
        return (
            self._vectorizer is not None
            and self._doc_matrix is not None
            and self._bm25_idf is not None
            and self._bm25_doc_len is not None
            and self._bm25_avgdl is not None
        )

    @property
    def document_count(self) -> int:
        return len(self._documents)

    def index_directory(self, directory: Path | str) -> None:
        documents = load_documents(directory)
        self._build_index(documents)

    def index_documents(self, documents: Iterable[Document]) -> None:
        docs = list(documents)
        if not docs:
            raise ValueError("No documents provided.")
        self._build_index(docs)

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        if not query.strip():
            return []
        self._ensure_ready()

        query_vec = self._vectorizer.transform([query])
        if self.algorithm == "tfidf":
            scores = cosine_similarity(query_vec, self._doc_matrix).flatten()
        else:
            scores = self._compute_bm25_scores(query_vec)

        if not np.any(scores):
            return []

        top_indices = scores.argsort()[::-1][:top_k]
        results: List[SearchResult] = []
        query_terms = self._tokenize_query(query)
        for idx in top_indices:
            document = self._documents[int(idx)]
            score = float(scores[idx])
            if score <= 0:
                continue
            snippet = self._build_snippet(document.content, query_terms)
            results.append(SearchResult(document=document, score=score, snippet=snippet))
        return results

    def save(self, directory: Path | str) -> None:
        self._ensure_ready()
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        joblib.dump(self._vectorizer, target / "vectorizer.joblib")
        joblib.dump(self._doc_matrix, target / "doc_matrix.joblib")
        if self.algorithm == "bm25":
            joblib.dump(
                {
                    "idf": self._bm25_idf,
                    "doc_len": self._bm25_doc_len,
                    "avgdl": self._bm25_avgdl,
                    "bm25_k1": self.bm25_k1,
                    "bm25_b": self.bm25_b,
                },
                target / "bm25_stats.joblib",
            )
        elif (target / "bm25_stats.joblib").exists():
            (target / "bm25_stats.joblib").unlink()

        metadata = {
            "algorithm": self.algorithm,
            "settings": {
                "stop_words": self.stop_words,
                "max_features": self.max_features,
                "ngram_range": self.ngram_range,
            },
            "documents": [
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "content": doc.content,
                    "source_path": doc.source_path,
                }
                for doc in self._documents
            ],
        }
        with (target / "documents.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def load(self, directory: Path | str) -> None:
        target = Path(directory)
        vectorizer_path = target / "vectorizer.joblib"
        matrix_path = target / "doc_matrix.joblib"
        metadata_path = target / "documents.json"
        if not vectorizer_path.exists() or not matrix_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing index files in {target}. Expected vectorizer.joblib, doc_matrix.joblib, and documents.json."
            )

        self._vectorizer = joblib.load(vectorizer_path)
        self._doc_matrix = joblib.load(matrix_path)
        with metadata_path.open("r", encoding="utf-8") as f:
            raw_metadata = json.load(f)

        if isinstance(raw_metadata, dict):
            metadata = raw_metadata
            self.algorithm = metadata.get("algorithm", "tfidf")
            settings = metadata.get("settings", {})
            documents_data = metadata.get("documents", [])
        else:
            metadata = {}
            documents_data = raw_metadata
            settings = {}
            self.algorithm = "tfidf"

        self.stop_words = settings.get("stop_words", self.stop_words)
        self.max_features = settings.get("max_features", self.max_features)
        self.ngram_range = tuple(settings.get("ngram_range", self.ngram_range))
        self._documents = [Document(**entry) for entry in documents_data]

        bm25_stats_path = target / "bm25_stats.joblib"
        if self.algorithm == "bm25":
            if not bm25_stats_path.exists():
                raise FileNotFoundError(
                    f"Missing bm25_stats.joblib in {target} required for BM25 index."
                )
            bm25_stats = joblib.load(bm25_stats_path)
            self._bm25_idf = bm25_stats["idf"]
            self._bm25_doc_len = bm25_stats["doc_len"]
            self._bm25_avgdl = bm25_stats["avgdl"]
            self.bm25_k1 = bm25_stats.get("bm25_k1", self.bm25_k1)
            self.bm25_b = bm25_stats.get("bm25_b", self.bm25_b)
        else:
            self._bm25_idf = None
            self._bm25_doc_len = None
            self._bm25_avgdl = None

    def _build_index(self, documents: Sequence[Document]) -> None:
        corpus = [doc.content for doc in documents]
        if self.algorithm == "tfidf":
            vectorizer: CountVectorizer | TfidfVectorizer = TfidfVectorizer(
                stop_words=self.stop_words,
                max_features=self.max_features,
                ngram_range=self.ngram_range,
            )
            matrix = vectorizer.fit_transform(corpus).tocsr()
            self._bm25_idf = None
            self._bm25_doc_len = None
            self._bm25_avgdl = None
        else:
            vectorizer = CountVectorizer(
                stop_words=self.stop_words,
                max_features=self.max_features,
                ngram_range=self.ngram_range,
            )
            matrix = vectorizer.fit_transform(corpus).tocsr().astype(np.float64)
            self._prepare_bm25_stats(matrix)

        self._vectorizer = vectorizer
        self._doc_matrix = matrix
        self._documents = list(documents)

    def _ensure_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError("Search engine has no index. Call index_directory or load first.")

    @staticmethod
    def _tokenize_query(query: str) -> List[str]:
        return [token for token in re.findall(r"\w+", query.lower()) if token]

    def _build_snippet(self, text: str, query_terms: Sequence[str], window: int = 60) -> str:
        if not query_terms:
            return text[: window * 2]

        pattern = re.compile("|".join(re.escape(term) for term in query_terms), re.IGNORECASE)
        match = pattern.search(text)
        if match:
            start = max(match.start() - window, 0)
            end = min(match.end() + window, len(text))
        else:
            start = 0
            end = min(len(text), window * 2)
        snippet = text[start:end].strip()
        return pattern.sub(lambda m: f"*{m.group(0)}*", snippet)

    def _prepare_bm25_stats(self, term_freq_matrix: sparse.csr_matrix) -> None:
        doc_lengths = np.asarray(term_freq_matrix.sum(axis=1)).ravel()
        avgdl = float(doc_lengths.mean()) if doc_lengths.size else 0.0
        df = np.bincount(
            term_freq_matrix.indices,
            minlength=term_freq_matrix.shape[1],
        )
        num_docs = term_freq_matrix.shape[0]
        idf = np.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)

        self._bm25_doc_len = doc_lengths
        self._bm25_avgdl = avgdl
        self._bm25_idf = idf

    def _compute_bm25_scores(self, query_vec: sparse.csr_matrix) -> np.ndarray:
        if query_vec.nnz == 0:
            return np.zeros(len(self._documents), dtype=np.float64)

        assert self._doc_matrix is not None
        assert self._bm25_idf is not None
        assert self._bm25_doc_len is not None
        assert self._bm25_avgdl is not None

        scores = np.zeros(self._doc_matrix.shape[0], dtype=np.float64)
        doc_lengths = self._bm25_doc_len
        avgdl = self._bm25_avgdl or 1.0
        k1 = self.bm25_k1
        b = self.bm25_b

        query_indices = query_vec.indices
        query_values = query_vec.data
        for term_idx, q_weight in zip(query_indices, query_values):
            column = self._doc_matrix.getcol(term_idx).toarray().ravel()
            if not np.any(column):
                continue
            idf = self._bm25_idf[term_idx]
            numerator = column * (k1 + 1.0)
            denominator = column + k1 * (1.0 - b + b * (doc_lengths / avgdl))
            scores += idf * (numerator / (denominator + 1e-12)) * float(q_weight)

        return scores
