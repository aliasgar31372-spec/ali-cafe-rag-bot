"""Hybrid semantic (ChromaDB) + keyword (BM25) retriever with RRF fusion."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from rank_bm25 import BM25Okapi

from backend.rag.ingest import DocumentChunk, load_all_documents

COLLECTION_NAME = "ali_cafe_kb"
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
    """Ranked search hit returned by the hybrid retriever."""

    chunk_id: str
    text: str
    metadata: dict[str, str]
    rrf_score: float
    semantic_similarity: float
    bm25_score: float


class HybridKnowledgeRetriever:
    """Thread-safe ChromaDB + BM25 hybrid index over the Ali Cafe KB."""

    def __init__(self, kb_dir: Path, chroma_dir: Path) -> None:
        self.kb_dir = kb_dir
        self.chroma_dir = chroma_dir
        self._lock = threading.RLock()

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embed_fn = ONNXMiniLM_L6_V2(
            preferred_providers=["CPUExecutionProvider"]
        )
        self._collection = self._get_or_create_collection()

        self._chunks: list[DocumentChunk] = []
        self._chunk_by_id: dict[str, DocumentChunk] = {}
        self._bm25: BM25Okapi | None = None
        self.last_indexed_at: str | None = None

        self._sync_or_build_on_startup()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def _sync_or_build_on_startup(self) -> None:
        """Build BM25 corpus from KB and ensure ChromaDB matches."""
        with self._lock:
            chunks = load_all_documents(self.kb_dir)
            if self._collection.count() != len(chunks) or not chunks:
                self.reindex()
            else:
                self._set_bm25_corpus(chunks)
                self.last_indexed_at = datetime.now(timezone.utc).isoformat()

    def _set_bm25_corpus(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        self._chunk_by_id = {c.chunk_id: c for c in chunks}
        if chunks:
            tokenized = [_tokenize(c.text + " " + c.metadata.get("section", "")) for c in chunks]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def reindex(self) -> dict[str, Any]:
        """Reload all KB files and rebuild ChromaDB + BM25 from scratch."""
        with self._lock:
            chunks = load_all_documents(self.kb_dir)
            try:
                self._client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            self._collection = self._get_or_create_collection()

            if chunks:
                self._collection.add(
                    ids=[c.chunk_id for c in chunks],
                    documents=[c.text for c in chunks],
                    metadatas=[c.metadata for c in chunks],
                )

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
        """Run semantic + BM25 hybrid retrieval combined via RRF."""
        clean_query = query.strip()
        if not clean_query:
            return []

        with self._lock:
            if not self._chunks:
                return []

            n_results = min(max(top_k * 2, 8), len(self._chunks))

            # 1. Semantic vector search via ChromaDB (cosine distance -> similarity).
            sem_res = self._collection.query(
                query_texts=[clean_query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
            sem_ids = (sem_res.get("ids") or [[]])[0]
            sem_dists = (sem_res.get("distances") or [[]])[0]
            sem_sim_map: dict[str, float] = {}
            sem_rank_map: dict[str, int] = {}
            for rank, (cid, dist) in enumerate(zip(sem_ids, sem_dists), start=1):
                sem_rank_map[cid] = rank
                sem_sim_map[cid] = max(0.0, 1.0 - float(dist))

            # 2. Keyword BM25 search.
            bm25_score_map: dict[str, float] = {}
            bm25_rank_map: dict[str, int] = {}
            if self._bm25 is not None:
                q_tokens = _tokenize(clean_query)
                if q_tokens:
                    scores = self._bm25.get_scores(q_tokens)
                    ranked = sorted(
                        (
                            (self._chunks[i].chunk_id, float(scores[i]))
                            for i in range(len(self._chunks))
                            if scores[i] > 0
                        ),
                        key=lambda item: item[1],
                        reverse=True,
                    )[:n_results]
                    for rank, (cid, score) in enumerate(ranked, start=1):
                        bm25_rank_map[cid] = rank
                        bm25_score_map[cid] = score

            # 3. Reciprocal Rank Fusion (RRF, k=60).
            candidate_ids = set(sem_rank_map) | set(bm25_rank_map)
            fused: list[RetrievedChunk] = []
            rrf_k = 60.0
            for cid in candidate_ids:
                chunk = self._chunk_by_id.get(cid)
                if chunk is None:
                    continue
                rrf = 0.0
                if cid in sem_rank_map:
                    rrf += 1.0 / (rrf_k + sem_rank_map[cid])
                if cid in bm25_rank_map:
                    rrf += 1.0 / (rrf_k + bm25_rank_map[cid])
                fused.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=chunk.text,
                        metadata=chunk.metadata,
                        rrf_score=rrf,
                        semantic_similarity=sem_sim_map.get(cid, 0.0),
                        bm25_score=bm25_score_map.get(cid, 0.0),
                    )
                )

            fused.sort(key=lambda r: r.rrf_score, reverse=True)
            return fused[:top_k]
