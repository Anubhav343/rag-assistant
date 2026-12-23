"""Question answering: retrieve, drop irrelevant hits, generate, and report cited sources."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from django.conf import settings

from .generation import REFUSAL, build_prompt, generate, is_refusal, parse_citations
from .retrieval import page_label, retrieve


@dataclass(frozen=True)
class Source:
    number: int
    document_title: str
    page_start: int
    page_end: int
    pages: str
    text: str
    score: float
    cited: bool


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    refused: bool
    refusal_reason: str | None
    sources: list[Source] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


def answer_question(question: str, top_k: int | None = None, min_score: float | None = None) -> Answer:
    """Answer ``question`` from the indexed documents.

    Refuses without calling the model when the best retrieved chunk's cosine
    similarity is below ``min_score``; otherwise every retrieved chunk is used,
    since hybrid retrieval can rank a lexical match above a dense one.
    """
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    top_k = top_k or settings.RAG_TOP_K
    min_score = settings.RAG_MIN_SCORE if min_score is None else min_score

    started = time.perf_counter()
    hits = retrieve(question, top_k)
    if not any(hit.score >= min_score for hit in hits):
        hits = []
    retrieval_ms = (time.perf_counter() - started) * 1000

    if not hits:
        return Answer(question, REFUSAL, True, "low_relevance", retrieval_ms=retrieval_ms)

    started = time.perf_counter()
    text = generate(build_prompt(question, hits))
    generation_ms = (time.perf_counter() - started) * 1000

    refused = is_refusal(text)
    cited = set() if refused else parse_citations(text, len(hits))
    sources = [
        Source(
            number=number,
            document_title=hit.document_title,
            page_start=hit.page_start,
            page_end=hit.page_end,
            pages=page_label(hit.page_start, hit.page_end),
            text=hit.text,
            score=hit.score,
            cited=number in cited,
        )
        for number, hit in enumerate(hits, start=1)
    ]
    return Answer(
        question=question,
        text=text,
        refused=refused,
        refusal_reason="model_refusal" if refused else None,
        sources=sources,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
    )
