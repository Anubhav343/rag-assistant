"""PDF ingestion pipeline: extract pages, chunk, embed, store, and update the index.

The database is the source of truth for chunks and embeddings; the FAISS index
is derived from it and can always be rebuilt with ``rebuild_index``.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from django.conf import settings
from django.db import transaction

from . import indexing
from .chunking import chunk_pages
from .embedding import (
    embed_documents,
    matrix_from_blobs,
    max_sequence_tokens,
    to_bytes,
    token_counts,
)
from .models import Chunk, Document


class IngestError(RuntimeError):
    pass


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    skipped: bool
    pages: int = 0
    chunks: int = 0
    mean_tokens: float = 0.0
    seconds: float = 0.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pages(path: Path) -> list[tuple[int, str]]:
    with pymupdf.open(path) as pdf:
        return [(i + 1, " ".join(page.get_text("text").split())) for i, page in enumerate(pdf)]


def _set_status(document: Document, status: str) -> None:
    document.processing_status = status
    document.save(update_fields=["processing_status", "updated_at"])

    
def ingest_document(document: Document, *, force: bool = False) -> IngestResult:
    """Chunk, embed and index ``document``; a no-op if its content is unchanged."""
    path = Path(document.file.path)
    digest = file_sha256(path)
    unchanged = (
        document.processing_status == Document.ProcessingStatus.COMPLETED
        and document.file_hash == digest
    )
    if unchanged and not force:
        return IngestResult(document_id=document.pk, skipped=True)

    _set_status(document, Document.ProcessingStatus.PROCESSING)
    started = time.perf_counter()
    try:
        pages = extract_pages(path)
        chunks = chunk_pages(
            pages,
            max_tokens=min(settings.RAG_CHUNK_MAX_TOKENS, max_sequence_tokens()),
            overlap_tokens=settings.RAG_CHUNK_OVERLAP_TOKENS,
            cost_fn=token_counts,
        )
        if not chunks:
            raise IngestError(f"no extractable text in {path.name}")
        vectors = embed_documents([c.text for c in chunks])

        with transaction.atomic():
            old_ids = list(document.chunks.values_list("id", flat=True))
            document.chunks.all().delete()
            Chunk.objects.bulk_create(
                Chunk(
                    document=document,
                    chunk_index=c.index,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    token_count=c.token_count,
                    original_text=c.text,
                    embedding=to_bytes(v),
                    embedding_model=settings.RAG_EMBEDDING_MODEL,
                )
                for c, v in zip(chunks, vectors)
            )
            document.file_hash = digest
            document.page_count = len(pages)
            document.processing_status = Document.ProcessingStatus.COMPLETED
            document.save(update_fields=["file_hash", "page_count", "processing_status", "updated_at"])
        new_ids = list(document.chunks.order_by("chunk_index").values_list("id", flat=True))

        if indexing.load_index() is None:
            rebuild_index()
        else:
            indexing.remove_ids(old_ids)
            indexing.add_vectors(new_ids, vectors)
    except Exception:
        _set_status(document, Document.ProcessingStatus.FAILED)
        raise

    return IngestResult(
        document_id=document.pk,
        skipped=False,
        pages=len(pages),
        chunks=len(chunks),
        mean_tokens=float(np.mean([c.token_count for c in chunks])),
        seconds=time.perf_counter() - started,
    )


def rebuild_index() -> int:
    rows = list(
        Chunk.objects.filter(
            embedding__isnull=False, embedding_model=settings.RAG_EMBEDDING_MODEL
        ).values_list("id", "embedding")
    )
    if not rows:
        return 0
    ids = [r[0] for r in rows]
    return indexing.rebuild(ids, matrix_from_blobs([r[1] for r in rows]))


def delete_document(document: Document) -> None:
    indexing.remove_ids(list(document.chunks.values_list("id", flat=True)))
    document.delete()
