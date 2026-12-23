"""PDF text extraction with no framework dependencies."""
from __future__ import annotations

from pathlib import Path

import pymupdf


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return ``(1-based page number, whitespace-normalised text)`` for each page."""
    with pymupdf.open(path) as pdf:
        return [(i + 1, " ".join(page.get_text("text").split())) for i, page in enumerate(pdf)]
