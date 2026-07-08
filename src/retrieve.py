"""Hybrid retrieval: BM25 + vector search."""

import json
import re
from dataclasses import dataclass

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DATA_PROCESSED,
    EMBEDDING_MODEL,
    HYBRID_BM25_WEIGHT,
    HYBRID_VECTOR_WEIGHT,
    TOP_K_BM25,
    TOP_K_FINAL,
    TOP_K_VECTOR,
)
from src.embed import get_chroma_client


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    title: str
    source_url: str
    doc_id: str
    score: float
    vector_score: float = 0.0
    bm25_score: float = 0.0


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self):
        self.chunks: list[dict] = json.loads(
            (DATA_PROCESSED / "chunks.json").read_text(encoding="utf-8")
        )
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.tokenized = [_tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.collection: chromadb.Collection = get_chroma_client().get_collection(COLLECTION_NAME)

    def _vector_search(self, query: str, top_k: int = TOP_K_VECTOR) -> list[tuple[str, float]]:
        embedding = self.model.encode([query], show_progress_bar=False).tolist()
        results = self.collection.query(query_embeddings=embedding, n_results=top_k)
        ids = results["ids"][0]
        distances = results["distances"][0]
        # cosine distance -> similarity
        return [(cid, 1.0 - dist) for cid, dist in zip(ids, distances)]

    def _bm25_search(self, query: str, top_k: int = TOP_K_BM25) -> list[tuple[str, float]]:
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        max_score = ranked[0][1] if ranked and ranked[0][1] > 0 else 1.0
        return [(self.chunks[i]["chunk_id"], s / max_score) for i, s in ranked]

    def retrieve(self, query: str, top_k: int = TOP_K_FINAL) -> list[RetrievedChunk]:
        vector_hits = dict(self._vector_search(query))
        bm25_hits = dict(self._bm25_search(query))

        all_ids = set(vector_hits) | set(bm25_hits)
        combined: list[tuple[str, float, float, float]] = []
        for cid in all_ids:
            v = vector_hits.get(cid, 0.0)
            b = bm25_hits.get(cid, 0.0)
            score = HYBRID_VECTOR_WEIGHT * v + HYBRID_BM25_WEIGHT * b
            combined.append((cid, score, v, b))

        combined.sort(key=lambda x: x[1], reverse=True)
        results: list[RetrievedChunk] = []
        for cid, score, v, b in combined[:top_k]:
            chunk = self.chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=chunk["text"],
                    title=chunk["title"],
                    source_url=chunk["source_url"],
                    doc_id=chunk["doc_id"],
                    score=score,
                    vector_score=v,
                    bm25_score=b,
                )
            )
        return results


_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
