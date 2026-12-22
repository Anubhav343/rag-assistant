"""Gold question set: loading and validation against the source PDFs.

Gold labels are PDF page indices (1-based), not printed page numbers. A
question is answerable if it names a document and gold pages; each gold page
must contain at least one ``evidence`` string, and each evidence string must
appear on at least one gold page, so a label cannot silently drift from the
text. Unanswerable questions list ``absent_terms`` that must not occur in any
document.

Run ``python -m evaluation.dataset`` to validate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

QUESTIONS_PATH = Path(__file__).with_name("questions.jsonl")


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    doc: str | None
    gold_pages: tuple[int, ...]
    evidence: tuple[str, ...]
    absent_terms: tuple[str, ...]
    type: str
    answerable: bool


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    questions = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            questions.append(
                Question(
                    id=raw["id"],
                    question=raw["question"],
                    doc=raw["doc"],
                    gold_pages=tuple(raw["gold_pages"]),
                    evidence=tuple(raw["evidence"]),
                    absent_terms=tuple(raw.get("absent_terms", ())),
                    type=raw["type"],
                    answerable=raw["answerable"],
                )
            )
    return questions


def _norm(text: str) -> str:
    return " ".join(text.split())


def validate(questions: list[Question], pages_by_doc: dict[str, dict[int, str]]) -> list[str]:
    """Return a list of human-readable problems; empty means the set is consistent."""
    problems: list[str] = []
    seen: set[str] = set()
    for q in questions:
        if q.id in seen:
            problems.append(f"{q.id}: duplicate id")
        seen.add(q.id)

        if not q.answerable:
            if q.gold_pages or q.doc:
                problems.append(f"{q.id}: unanswerable question has a doc or gold pages")
            for term in q.absent_terms:
                for doc, pages in pages_by_doc.items():
                    hits = [n for n, t in pages.items() if term.lower() in t.lower()]
                    if hits:
                        problems.append(f"{q.id}: absent term {term!r} found in {doc} pages {hits[:5]}")
            if not q.absent_terms:
                problems.append(f"{q.id}: no absent_terms to check")
            continue

        pages = pages_by_doc.get(q.doc or "")
        if pages is None:
            problems.append(f"{q.id}: unknown document {q.doc!r}")
            continue
        if not q.gold_pages or not q.evidence:
            problems.append(f"{q.id}: answerable question needs gold_pages and evidence")
            continue
        for page in q.gold_pages:
            text = _norm(pages.get(page, ""))
            if not any(_norm(e) in text for e in q.evidence):
                problems.append(f"{q.id}: gold page {page} contains none of the evidence strings")
        for e in q.evidence:
            if not any(_norm(e) in _norm(pages.get(p, "")) for p in q.gold_pages):
                problems.append(f"{q.id}: evidence {e!r} not on any gold page")
    return problems


def main() -> int:
    import os

    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "assistant.settings")
    django.setup()
    from django.conf import settings

    from core.pdf import extract_pages

    pages_by_doc = {
        path.stem: dict(extract_pages(path))
        for path in sorted(Path(settings.RAG_DOCUMENTS_DIR).glob("*.pdf"))
    }
    questions = load_questions()
    problems = validate(questions, pages_by_doc)
    answerable = sum(q.answerable for q in questions)
    print(f"{len(questions)} questions ({answerable} answerable, {len(questions) - answerable} not)")
    for problem in problems:
        print("  PROBLEM", problem)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
