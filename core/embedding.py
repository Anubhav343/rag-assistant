"""Sentence-embedding model access and vector (de)serialisation.

Models are loaded lazily on first use so that importing this module is cheap
and tests can run without model weights. All vectors are float32 and
L2-normalised, which makes inner product equal to cosine similarity. Every
function takes an optional model name and otherwise uses ``RAG_EMBEDDING_MODEL``.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from django.conf import settings

_TOKENIZE_BATCH = 20_000


@lru_cache(maxsize=4)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def get_embedder(model_name: str | None = None):
    return _load(model_name or settings.RAG_EMBEDDING_MODEL)


def max_sequence_tokens(model_name: str | None = None) -> int:
    """Tokens the model can embed per text, excluding its special tokens."""
    return int(get_embedder(model_name).max_seq_length) - 2


def token_counts(words: Sequence[str], model_name: str | None = None) -> list[int]:
    """Per-word wordpiece counts; words are tokenised independently of context."""
    tokenizer = get_embedder(model_name).tokenizer
    counts: list[int] = []
    for i in range(0, len(words), _TOKENIZE_BATCH):
        batch = list(words[i : i + _TOKENIZE_BATCH])
        encoded = tokenizer(batch, add_special_tokens=False)["input_ids"]
        counts.extend(len(ids) for ids in encoded)
    return counts


def embed_documents(texts: Sequence[str], model_name: str | None = None) -> np.ndarray:
    return get_embedder(model_name).encode(
        list(texts),
        batch_size=settings.RAG_EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def embed_query(text: str, model_name: str | None = None, prefix: str | None = None) -> np.ndarray:
    """Return a ``(1, dim)`` matrix; ``prefix`` defaults to ``RAG_QUERY_PREFIX``."""
    prefix = settings.RAG_QUERY_PREFIX if prefix is None else prefix
    return embed_documents([prefix + text], model_name)


def to_bytes(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def matrix_from_blobs(blobs: Sequence[bytes]) -> np.ndarray:
    return np.vstack([np.frombuffer(bytes(b), dtype="<f4") for b in blobs])
