"""Retrieval metrics, bootstrap confidence intervals and threshold sweeps.

Pure numpy; no Django or model dependencies. A retrieved item is represented
as ``(document, page_start, page_end)`` and is relevant when it comes from the
gold document and its page span intersects a gold page.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Span = tuple[str, int, int]


def is_relevant(span: Span, doc: str, gold_pages: Iterable[int]) -> bool:
    d, start, end = span
    return d == doc and any(start <= p <= end for p in gold_pages)


def relevance_flags(ranked: Sequence[Span], doc: str, gold_pages: Sequence[int]) -> list[bool]:
    return [is_relevant(s, doc, gold_pages) for s in ranked]


def hit_at_k(flags: Sequence[bool], k: int) -> float:
    return float(any(flags[:k]))


def reciprocal_rank(flags: Sequence[bool], k: int = 10) -> float:
    for rank, flag in enumerate(flags[:k], start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def page_recall_at_k(ranked: Sequence[Span], doc: str, gold_pages: Sequence[int], k: int) -> float:
    """Fraction of gold pages covered by the page spans of the top-k results."""
    if not gold_pages:
        raise ValueError("gold_pages must not be empty")
    covered = {
        p
        for d, start, end in ranked[:k]
        if d == doc
        for p in gold_pages
        if start <= p <= end
    }
    return len(covered) / len(set(gold_pages))


def bootstrap_ci(values: Sequence[float], n_resamples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval, resampling questions."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_resamples, len(arr)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 5000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean per-question difference ``b - a`` with a 95% interval.

    An interval that excludes zero indicates the difference is unlikely to come
    from question sampling alone.
    """
    return bootstrap_ci(np.asarray(b, dtype=float) - np.asarray(a, dtype=float), n_resamples, seed)


def threshold_sweep(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    thresholds: Sequence[float],
) -> list[dict[str, float]]:
    """For each threshold, the share of answerable questions kept and unanswerable refused.

    Scores are each question's top-1 retrieval score; a question is kept when
    its score is at least the threshold.
    """
    ans = np.asarray(answerable_scores, dtype=float)
    unans = np.asarray(unanswerable_scores, dtype=float)
    rows = []
    for t in thresholds:
        kept = float((ans >= t).mean()) if len(ans) else 0.0
        refused = float((unans < t).mean()) if len(unans) else 0.0
        rows.append(
            {
                "threshold": float(t),
                "answerable_kept": kept,
                "unanswerable_refused": refused,
                "balanced_accuracy": (kept + refused) / 2,
            }
        )
    return rows
