"""Retrieval benchmark: compare chunking configs on the gold question set.

Usage (from the project root, inside the virtualenv)::

    python -m evaluation.run_retrieval
    python -m evaluation.run_retrieval --model BAAI/bge-small-en-v1.5 --query-prefix ""

For each config it reports Hit@k, MRR@10 and page recall over the answerable
questions with 95% bootstrap intervals, paired differences against the first
config, a per-document breakdown, and a score-threshold sweep that separates
answerable from unanswerable questions. Results are written to
``evaluation/results/``.

Relevance is page-based: a chunk is relevant if it comes from the gold document
and its page span intersects a gold page. Larger chunks span more pages, so this
slightly favours them; treat comparisons across very different chunk sizes with
that in mind.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import django
import numpy as np

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "assistant.settings")
django.setup()

from django.conf import settings  # noqa: E402

from core.embedding import embed_query  # noqa: E402

from . import metrics  # noqa: E402
from .corpus import DEFAULT_CONFIGS, ChunkConfig, Corpus, build_corpus  # noqa: E402
from .dataset import Question, load_questions  # noqa: E402

RESULTS_DIR = Path(__file__).with_name("results")
KS = (1, 3, 5, 10)
THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.66, 0.05)]


def evaluate(corpus: Corpus, questions: list[Question], model: str, prefix: str) -> dict:
    per_question: dict[str, dict[str, float]] = {}
    answerable_top1: list[float] = []
    unanswerable_top1: list[float] = []

    for q in questions:
        vector = embed_query(q.question, model, prefix)
        idx, scores = corpus.rank(vector, max(KS))
        if not q.answerable:
            unanswerable_top1.append(scores[0])
            continue
        ranked = [corpus.spans[i] for i in idx]
        flags = metrics.relevance_flags(ranked, q.doc, q.gold_pages)
        row = {f"hit@{k}": metrics.hit_at_k(flags, k) for k in KS}
        row["mrr@10"] = metrics.reciprocal_rank(flags, 10)
        row["page_recall@5"] = metrics.page_recall_at_k(ranked, q.doc, q.gold_pages, 5)
        per_question[q.id] = row
        answerable_top1.append(scores[0])

    return {
        "per_question": per_question,
        "answerable_top1": answerable_top1,
        "unanswerable_top1": unanswerable_top1,
    }


def summarise(per_question: dict[str, dict[str, float]]) -> dict[str, tuple[float, float, float]]:
    names = next(iter(per_question.values())).keys()
    return {
        name: metrics.bootstrap_ci([row[name] for row in per_question.values()])
        for name in names
    }


def by_document(per_question: dict, questions: list[Question]) -> dict[str, dict[str, float]]:
    docs = {q.id: q.doc for q in questions}
    groups: dict[str, list[dict]] = defaultdict(list)
    for qid, row in per_question.items():
        groups[docs[qid]].append(row)
    return {
        doc: {
            "n": len(rows),
            "hit@5": float(np.mean([r["hit@5"] for r in rows])),
            "mrr@10": float(np.mean([r["mrr@10"] for r in rows])),
        }
        for doc, rows in groups.items()
    }


def fmt(stat: tuple[float, float, float]) -> str:
    mean, lo, hi = stat
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def render_markdown(model: str, runs: list[dict], n_answerable: int, n_unanswerable: int) -> str:
    lines = [
        f"# Retrieval benchmark: `{model}`",
        "",
        f"{n_answerable} answerable and {n_unanswerable} unanswerable questions; "
        "values are means with 95% bootstrap intervals over questions.",
        "",
        "| Config | Chunks | Mean words | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Page recall@5 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        s = run["summary"]
        lines.append(
            f"| {run['config']} | {run['n_chunks']} | {run['mean_words']:.0f} | "
            + " | ".join(fmt(s[m]) for m in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr@10", "page_recall@5"))
            + " |"
        )

    base = runs[0]
    lines += ["", f"## Paired difference vs `{base['config']}` (config minus baseline)", ""]
    lines += ["| Config | Δ Hit@5 | Δ MRR@10 |", "|---|---|---|"]
    for run in runs[1:]:
        lines.append(f"| {run['config']} | {fmt(run['delta_hit5'])} | {fmt(run['delta_mrr'])} |")

    lines += ["", "## Hit@5 / MRR@10 by document", "", "| Config | Document | n | Hit@5 | MRR@10 |", "|---|---|---|---|---|"]
    for run in runs:
        for doc, row in sorted(run["by_document"].items()):
            lines.append(f"| {run['config']} | {doc} | {row['n']} | {row['hit@5']:.2f} | {row['mrr@10']:.2f} |")

    deployed = f"tok-{settings.RAG_CHUNK_MAX_TOKENS}"
    sweep_run = next((r for r in runs if r["config"] == deployed), runs[-1])
    lines += [
        "",
        f"## Score threshold sweep (`{sweep_run['config']}`, top-1 cosine score)",
        "",
        "Tuned on this same question set, so treat the suggested value as provisional.",
        "",
        "| Threshold | Answerable kept | Unanswerable refused | Balanced accuracy |",
        "|---|---|---|---|",
    ]
    for row in sweep_run["sweep"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['answerable_kept']:.2f} | "
            f"{row['unanswerable_refused']:.2f} | {row['balanced_accuracy']:.2f} |"
        )
    ans, unans = sweep_run["answerable_top1"], sweep_run["unanswerable_top1"]
    lines += [
        "",
        f"Top-1 score, answerable: median {np.median(ans):.2f}, min {min(ans):.2f}, max {max(ans):.2f}. "
        f"Unanswerable: median {np.median(unans):.2f}, min {min(unans):.2f}, max {max(unans):.2f}.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=settings.RAG_EMBEDDING_MODEL)
    parser.add_argument("--query-prefix", default=settings.RAG_QUERY_PREFIX)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--configs", nargs="*", help="subset of config names to run")
    args = parser.parse_args()
    configs: list[ChunkConfig] = [c for c in DEFAULT_CONFIGS if not args.configs or c.name in args.configs]
    questions = load_questions()
    n_answerable = sum(q.answerable for q in questions)

    runs: list[dict] = []
    for config in configs:
        print(f"[{config.name}] building corpus ...", flush=True)
        corpus = build_corpus(config, args.model, use_cache=not args.no_cache)
        result = evaluate(corpus, questions, args.model, args.query_prefix)
        mean_words = float(np.mean([len(t.split()) for t in corpus.texts]))
        runs.append(
            {
                "config": config.name,
                "n_chunks": len(corpus.spans),
                "mean_words": mean_words,
                "per_question": result["per_question"],
                "summary": summarise(result["per_question"]),
                "by_document": by_document(result["per_question"], questions),
                "answerable_top1": result["answerable_top1"],
                "unanswerable_top1": result["unanswerable_top1"],
                "sweep": metrics.threshold_sweep(
                    result["answerable_top1"], result["unanswerable_top1"], THRESHOLDS
                ),
            }
        )

    base = runs[0]
    ids = list(base["per_question"])
    for run in runs[1:]:
        for key, metric in (("delta_hit5", "hit@5"), ("delta_mrr", "mrr@10")):
            run[key] = metrics.paired_bootstrap(
                [base["per_question"][i][metric] for i in ids],
                [run["per_question"][i][metric] for i in ids],
            )

    n_unanswerable = len(questions) - n_answerable
    markdown = render_markdown(args.model, runs, n_answerable, n_unanswerable)
    print("\n" + markdown)

    RESULTS_DIR.mkdir(exist_ok=True)
    slug = args.model.replace("/", "_")
    (RESULTS_DIR / f"retrieval_{slug}.md").write_text(markdown, encoding="utf-8")
    (RESULTS_DIR / f"retrieval_{slug}.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(f"wrote evaluation/results/retrieval_{slug}.md and .json")


if __name__ == "__main__":
    main()
