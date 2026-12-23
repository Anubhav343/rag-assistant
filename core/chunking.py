"""Split page-tagged text into overlapping chunks sized by a token budget.

Pure functions with no Django or model dependencies. The caller supplies a
cost function that maps words to token counts, so the same code reproduces the
original word-based windows (cost of 1 per word) and model-aware windows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

CostFn = Callable[[Sequence[str]], Sequence[int]]


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    page_start: int
    page_end: int
    token_count: int


def word_cost(words: Sequence[str]) -> list[int]:
    return [1] * len(words)


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    max_tokens: int,
    overlap_tokens: int,
    cost_fn: CostFn = word_cost,
) -> list[TextChunk]:

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap < max_tokens")

    words: list[str] = []
    word_pages: list[int] = []
    for page_number, text in pages:
        page_words = text.split()
        words.extend(page_words)
        word_pages.extend([page_number] * len(page_words))
    if not words:
        return []

    costs = [max(1, int(c)) for c in cost_fn(words)] 
    if len(costs) != len(words):
        raise ValueError("cost_fn must return one cost per word")

    chunks: list[TextChunk] = []
    start = 0
    while start < len(words):
        end, total = start, 0
        while end < len(words) and (end == start or total + costs[end] <= max_tokens):
            total += costs[end]
            end += 1
        chunks.append(
            TextChunk(
                index=len(chunks),
                text=" ".join(words[start:end]),
                page_start=word_pages[start],
                page_end=word_pages[end - 1],
                token_count=total,
            )
        )
        if end >= len(words):
            break

        back, kept = end, 0
        while back > start + 1 and kept + costs[back - 1] <= overlap_tokens:
            back -= 1
            kept += costs[back]
        start = back
    return chunks
