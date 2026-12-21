"""Sentence-embedding model access and vector (de)serialisation.

The model is loaded lazily on first use so that importing this module is cheap
and tests can run without model weights. All vectors are float32 and
L2-normalised, which makes inner product equal to cosine similarity.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from django.conf import settings

_TOKENIZE_BATCH = 20_000


@lru_cache(maxsize=2)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def get_embedder():
    return _load(settings.RAG_EMBEDDING_MODEL)


def max_sequence_tokens() -> int:
    return int(get_embedder().max_seq_length) - 2  #excluding special tokens


def token_counts(words: Sequence[str]) -> list[int]:
    tokenizer = get_embedder().tokenizer
    counts: list[int] = []
    for i in range(0, len(words), _TOKENIZE_BATCH):
        batch = list(words[i : i + _TOKENIZE_BATCH])
        encoded = tokenizer(batch, add_special_tokens=False)["input_ids"]
        counts.extend(len(ids) for ids in encoded)
    return counts


def embed_documents(texts: Sequence[str]) -> np.ndarray:
    return get_embedder().encode(
        list(texts),
        batch_size=settings.RAG_EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """Return a ``(1, dim)`` matrix; applies the model's query prefix, if any."""
    return embed_documents([settings.RAG_QUERY_PREFIX + text])


def to_bytes(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def matrix_from_blobs(blobs: Sequence[bytes]) -> np.ndarray:
    return np.vstack([np.frombuffer(bytes(b), dtype="<f4") for b in blobs])
