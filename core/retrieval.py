"""Dense retrieval: embed a query, search FAISS, and hydrate chunks from the database."""
from __future__ import annotations

from dataclasses import dataclass

from . import indexing
from .embedding import embed_query
from .models import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    page_start: int
    page_end: int
    text: str
    score: float


def page_label(page_start: int, page_end: int) -> str:
    return f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"


def retrieve(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    hits = indexing.search(embed_query(query), top_k)
    chunks = Chunk.objects.select_related("document").in_bulk([chunk_id for chunk_id, _ in hits])
    results = []
    for chunk_id, score in hits:
        chunk = chunks.get(chunk_id)
        if chunk is None:  # index entry whose chunk row is gone; rebuild_index repairs it
            continue
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document.title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=chunk.original_text,
                score=score,
            )
        )
    return results
