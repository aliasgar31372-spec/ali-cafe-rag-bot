"""Lightweight BM25-only retriever for fast serverless deployment (no ChromaDB)."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from backend.rag.ingest import DocumentChunk, load_all_documents

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "have", "how", "i", "if", "in", "is", "it", "me", "my",
        "of", "on", "or", "our", "show", "tell", "that", "the", "this", "to",
        "we", "what", "when", "where", "which", "who", "will", "with", "you",
        "your",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class RetrievedChunk:
    """Ranked search hit returned by the retriever."""

    chunk_id: str
    text: str
    metadata: dict[str, str]
    rrf_score: float
    semantic_similarity: float
    bm25_score: float


class HybridKnowledgeRetriever:
    """Thread-safe in-memory BM25 index over the Ali Cafe KB."""

    def __init__(self, kb_dir: Path, chroma_dir: Path | None = None) -> None:
        self.kb_dir = kb_dir
        self.chroma_dir = chroma_dir
        self._lock = threading.RLock()

        self._chunks: list[DocumentChunk] = []
        self._chunk_by_id: dict[str, DocumentChunk] = {}
        self._bm25: BM25Okapi | None = None
        self.last_indexed_at: str | None = None

        self.reindex()

    def _set_bm25_corpus(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        self._chunk_by_id = {c.chunk_id: c for c in chunks}
        if chunks:
            tokenized = [
                _tokenize(
                    c.text
                    + " "
                    + c.metadata.get("section", "")
                    + " "
                    + c.metadata.get("category", "")
                )
                for c in chunks
            ]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def reindex(self) -> dict[str, Any]:
        """Reload all KB files and rebuild the in-memory BM25 index."""
        with self._lock:
            chunks = load_all_documents(self.kb_dir)
            self._set_bm25_corpus(chunks)
            self.last_indexed_at = datetime.now(timezone.utc).isoformat()
            return {
                "chunk_count": len(chunks),
                "last_indexed_at": self.last_indexed_at,
            }

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Run keyword BM25 retrieval."""
        clean_query = query.strip()
        if not clean_query:
            return []

        with self._lock:
            if not self._chunks or self._bm25 is None:
                return []

            q_tokens = _tokenize(clean_query)
            if not q_tokens:
                return []

            scores = self._bm25.get_scores(q_tokens)
            ranked = sorted(
                (
                    (self._chunks[i], float(scores[i]))
                    for i in range(len(self._chunks))
                    if scores[i] > 0
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:top_k]

            rrf_k = 60.0
            return [
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    rrf_score=1.0 / (rrf_k + rank),
                    semantic_similarity=0.0,
                    bm25_score=score,
                )
                for rank, (chunk, score) in enumerate(ranked, start=1)
            ]

