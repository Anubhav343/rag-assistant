"""Rank fusion for combining retrievers that score on incomparable scales."""
from __future__ import annotations

from typing import Hashable, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]], k: int = 60, top_n: int | None = None
) -> list[tuple[T, float]]:
    """Fuse ranked lists by summing ``1 / (k + rank)`` per item (rank starts at 1).

    Only ranks matter, so cosine similarities and BM25 scores need no
    normalisation. Ties break by first appearance across the input lists.
    """
    scores: dict[T, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda pair: -pair[1])
    return fused[:top_n] if top_n is not None else fused
