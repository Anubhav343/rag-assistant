"""Hybrid retrieval: dense FAISS search and BM25 merged by rank fusion, hydrated from the database.

``RetrievedChunk.score`` is always the cosine similarity between the query and
the chunk's stored embedding, whichever retriever surfaced it, so the refusal
threshold in ``core.qa`` has one meaning. ``fusion_score`` is the reciprocal
rank fusion score that determined the order (``None`` in dense mode).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from django.conf import settings
from django.db.models import Count, Max

from . import indexing
from .bm25 import BM25, tokenize
from .embedding import embed_query
from .fusion import reciprocal_rank_fusion
from .models import Chunk

MODES = ("hybrid", "dense")

# (chunk count, max chunk id), index, chunk ids in index order
_lexical_cache: tuple[tuple[int, int | None], BM25, list[int]] | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    page_start: int
    page_end: int
    text: str
    score: float
    fusion_score: float | None = None


def page_label(page_start: int, page_end: int) -> str:
    return f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"


def _lexical_index() -> tuple[BM25, list[int]]:
    """BM25 over all chunks, rebuilt only when the chunk set changes.

    Re-ingesting a document deletes its chunks and creates rows with new ids, so
    the signature changes on any ingest or delete, in every worker process.
    """
    global _lexical_cache
    stats = Chunk.objects.aggregate(n=Count("id"), top=Max("id"))
    signature = (stats["n"], stats["top"])
    if _lexical_cache is None or _lexical_cache[0] != signature:
        rows = list(Chunk.objects.order_by("id").values_list("id", "original_text"))
        _lexical_cache = (signature, BM25([tokenize(text) for _, text in rows]), [i for i, _ in rows])
    return _lexical_cache[1], _lexical_cache[2]


def _rank_ids(query: str, query_vector: np.ndarray, depth: int, mode: str) -> list[tuple[int, float | None]]:
    dense_ids = [chunk_id for chunk_id, _ in indexing.search(query_vector, depth)]
    if mode == "dense":
        return [(chunk_id, None) for chunk_id in dense_ids]
    bm25, chunk_ids = _lexical_index()
    lexical_ids = [chunk_ids[i] for i in bm25.rank(tokenize(query), depth)]
    return reciprocal_rank_fusion([dense_ids, lexical_ids], k=settings.RAG_RRF_K)


def retrieve(query: str, top_k: int = 5, mode: str | None = None) -> list[RetrievedChunk]:
    mode = mode or settings.RAG_RETRIEVAL_MODE
    if mode not in MODES:
        raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {MODES}")
    query_vector = embed_query(query)
    depth = max(settings.RAG_RETRIEVAL_DEPTH, top_k)
    ranked = _rank_ids(query, query_vector, depth, mode)

    chunks = Chunk.objects.select_related("document").in_bulk([chunk_id for chunk_id, _ in ranked])
    results = []
    for chunk_id, fusion_score in ranked:
        chunk = chunks.get(chunk_id)
        if chunk is None:  # index entry whose chunk row is gone; rebuild_index repairs it
            continue
        similarity = float(np.frombuffer(bytes(chunk.embedding), dtype="<f4") @ query_vector[0])
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document.title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=chunk.original_text,
                score=similarity,
                fusion_score=fusion_score,
            )
        )
        if len(results) == top_k:
            break
    return results
