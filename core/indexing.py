"""Persistent FAISS index keyed by Chunk primary key.

Uses an inner-product flat index (exact cosine on normalised vectors) wrapped
in an ID map, so vectors can be added and removed per document without a full
rebuild. Writes are atomic: the index is saved to a temporary file and moved
into place.
"""
from __future__ import annotations

import os
from typing import Sequence

import faiss
import numpy as np
from django.conf import settings

_cache: dict[str, tuple[int, faiss.Index]] = {}


class IndexNotBuilt(RuntimeError):
    pass


def index_path() -> str:
    return str(settings.RAG_INDEX_PATH)


def new_index(dim: int) -> faiss.Index:
    return faiss.IndexIDMap(faiss.IndexFlatIP(dim))


def load_index() -> faiss.Index | None:
    path = index_path()
    if not os.path.exists(path):
        _cache.pop(path, None)
        return None
    mtime = os.stat(path).st_mtime_ns
    cached = _cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    index = faiss.read_index(path)
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        return None  # e.g. a legacy L2 index; callers rebuild it
    _cache[path] = (mtime, index)
    return index


def save_index(index: faiss.Index) -> None:
    path = index_path()
    tmp = path + ".tmp"
    faiss.write_index(index, tmp)
    os.replace(tmp, path)
    _cache.pop(path, None)


def _as_ids(ids: Sequence[int]) -> np.ndarray:
    return np.asarray(ids, dtype="int64")


def rebuild(ids: Sequence[int], matrix: np.ndarray) -> int:
    index = new_index(matrix.shape[1])
    index.add_with_ids(np.ascontiguousarray(matrix, dtype="float32"), _as_ids(ids))
    save_index(index)
    return index.ntotal


def add_vectors(ids: Sequence[int], matrix: np.ndarray) -> int:
    index = load_index() or new_index(matrix.shape[1])
    if index.d != matrix.shape[1]:
        raise ValueError(f"index dimension {index.d} != vector dimension {matrix.shape[1]}")
    index.add_with_ids(np.ascontiguousarray(matrix, dtype="float32"), _as_ids(ids))
    save_index(index)
    return index.ntotal


def remove_ids(ids: Sequence[int]) -> int:
    index = load_index()
    if index is None or len(ids) == 0:
        return 0
    removed = index.remove_ids(_as_ids(ids))
    save_index(index)
    return int(removed)


def search(query: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return up to ``k`` ``(chunk_id, score)`` pairs, best first."""
    index = load_index()
    if index is None:
        raise IndexNotBuilt("FAISS index missing or incompatible; run `manage.py ingest --rebuild-index`.")
    if index.d != query.shape[1]:
        raise ValueError(f"index dimension {index.d} != query dimension {query.shape[1]}")
    scores, ids = index.search(np.ascontiguousarray(query, dtype="float32"), k)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
