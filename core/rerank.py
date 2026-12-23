"""Cross-encoder reranking of retrieved passages.

The model is loaded lazily on first use. A cross-encoder reads the query and a
passage together, which is slower than comparing precomputed embeddings but
more accurate, so it is applied only to a short candidate list.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from django.conf import settings


@lru_cache(maxsize=2)
def _load(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank_scores(query: str, passages: Sequence[str], model_name: str | None = None) -> list[float]:
    """Relevance score per passage (higher is better; not bounded to 0..1)."""
    model = _load(model_name or settings.RAG_RERANK_MODEL)
    scores = model.predict([(query, p) for p in passages], show_progress_bar=False)
    return [float(s) for s in scores]
