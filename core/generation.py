"""Grounded answer generation: prompt construction, Gemini calls and citation parsing."""
from __future__ import annotations

import re
import time
from typing import Sequence

from django.conf import settings

from .retrieval import RetrievedChunk, page_label

REFUSAL = "I cannot answer this based on the provided documents."

SYSTEM_INSTRUCTION = (
    "You answer questions using only the numbered sources provided. "
    "Cite the sources that support each claim with their numbers in square brackets, "
    "for example [1] or [2][3]. "
    f'If the sources do not contain the answer, reply exactly: "{REFUSAL}" '
    "Never use outside knowledge."
    "Don't use markdown."
)

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_RETRYABLE_CODES = {429, 500, 503, 504}


class GenerationError(RuntimeError):
    pass


def build_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    sources = "\n\n".join(
        f"[{number}] {chunk.document_title}, {page_label(chunk.page_start, chunk.page_end)}\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def parse_citations(text: str, source_count: int) -> set[int]:
    """Return the source numbers cited in ``text``, ignoring out-of-range numbers."""
    cited: set[int] = set()
    for group in _CITATION.findall(text):
        cited.update(int(n) for n in re.split(r"\s*,\s*", group))
    return {n for n in cited if 1 <= n <= source_count}


def is_refusal(text: str) -> bool:
    return text.strip().casefold().startswith(REFUSAL.casefold().rstrip("."))


def generate(prompt: str) -> str:
    """Call Gemini with retries on transient errors; raise ``GenerationError`` on failure."""
    if not settings.GEMINI_API_KEY:
        raise GenerationError("GEMINI_API_KEY is not set")
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0,
        http_options=types.HttpOptions(timeout=settings.GEMINI_TIMEOUT_SECONDS * 1000),  # milliseconds
    )
    attempts = settings.GEMINI_MAX_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL, contents=prompt, config=config
            )
        except errors.APIError as exc:
            if exc.code in _RETRYABLE_CODES and attempt < attempts:
                time.sleep(2**attempt)
                continue
            raise GenerationError(f"Gemini API error {exc.code} {exc.status}: {exc.message}") from exc
        except Exception as exc:
            raise GenerationError(f"{type(exc).__name__}: {exc}") from exc
        text = (response.text or "").strip()  # empty when the reply was blocked or had no text
        if not text:
            raise GenerationError("model returned an empty response")
        return text
    raise GenerationError("GEMINI_MAX_ATTEMPTS must be at least 1")
