"""Retrieval experiments: dense, BM25, hybrid fusion and cross-encoder reranking.

Usage (from the project root, inside the virtualenv)::

    python -m evaluation.run_experiments

Every pipeline searches the same chunks (cut once with the MiniLM tokenizer, at
the deployed chunk size), so differences come from the retriever, not from
chunking. Pipelines:

* ``dense-*``: cosine similarity over embeddings (MiniLM or bge-small).
* ``bm25``: lexical scoring.
* ``hybrid-*``: dense and BM25 top-50 lists merged with reciprocal rank fusion.
* ``*+rerank``: the top-30 fused candidates re-scored by a cross-encoder.

Reports Hit@k, MRR@10 and page recall with bootstrap intervals, paired
differences against ``dense-minilm``, breakdowns by document and question type,
and per-query latency (query embedding included, corpus embedding excluded).
Results are written to ``evaluation/results/experiments.{md,json}``.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .run_retrieval import fmt, summarise  # noqa: F401  (also configures Django)

from django.conf import settings  # noqa: E402

from core.bm25 import BM25, tokenize  # noqa: E402
from core.embedding import embed_query  # noqa: E402
from core.fusion import reciprocal_rank_fusion  # noqa: E402
from core.rerank import rerank_scores  # noqa: E402

from . import metrics  # noqa: E402
from .corpus import DEFAULT_CONFIGS, Corpus, build_corpus  # noqa: E402
from .dataset import Question, load_questions  # noqa: E402

MINILM = settings.RAG_EMBEDDING_MODEL
BGE = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = {BGE: "Represent this sentence for searching relevant passages: "}

DEPTH = 50
RRF_K = 60
RERANK_DEPTH = 30
FINAL_K = 10
RESULTS_DIR = Path(__file__).with_name("results")


@dataclass(frozen=True)
class Pipeline:
    name: str
    dense: str | None = None
    lexical: bool = False
    rerank: bool = False


PIPELINES = [
    Pipeline("dense-minilm", dense=MINILM),
    Pipeline("dense-bge", dense=BGE),
    Pipeline("bm25", lexical=True),
    Pipeline("hybrid-minilm", dense=MINILM, lexical=True),
    Pipeline("hybrid-bge", dense=BGE, lexical=True),
    Pipeline("hybrid-minilm+rerank", dense=MINILM, lexical=True, rerank=True),
    Pipeline("hybrid-bge+rerank", dense=BGE, lexical=True, rerank=True),
]


class Engine:
    def __init__(self, corpora: dict[str, Corpus]):
        first = next(iter(corpora.values()))
        if any(c.spans != first.spans for c in corpora.values()):
            raise ValueError("corpora must share identical chunks")
        self.corpora = corpora
        self.spans = first.spans
        self.texts = first.texts
        self.bm25 = BM25([tokenize(t) for t in self.texts])

    def retrieve(self, pipeline: Pipeline, query: str) -> list[int]:
        rankings: list[list[int]] = []
        if pipeline.dense:
            prefix = QUERY_PREFIX.get(pipeline.dense, settings.RAG_QUERY_PREFIX)
            vector = embed_query(query, pipeline.dense, prefix)
            rankings.append(self.corpora[pipeline.dense].rank(vector, DEPTH)[0])
        if pipeline.lexical:
            rankings.append(self.bm25.rank(tokenize(query), DEPTH))
        if len(rankings) == 1:
            ranked = rankings[0]
        else:
            ranked = [i for i, _ in reciprocal_rank_fusion(rankings, k=RRF_K)]
        if pipeline.rerank:
            candidates = ranked[:RERANK_DEPTH]
            scores = rerank_scores(query, [self.texts[i] for i in candidates])
            ranked = [candidates[j] for j in np.argsort(-np.asarray(scores), kind="stable")]
        return ranked[:FINAL_K]


def run_pipeline(engine: Engine, pipeline: Pipeline, questions: list[Question]) -> dict:
    answerable = [q for q in questions if q.answerable]
    engine.retrieve(pipeline, answerable[0].question)  # load models before timing
    per_question: dict[str, dict[str, float]] = {}
    latencies: list[float] = []
    for q in answerable:
        started = time.perf_counter()
        ranked = engine.retrieve(pipeline, q.question)
        latencies.append((time.perf_counter() - started) * 1000)
        spans = [engine.spans[i] for i in ranked]
        flags = metrics.relevance_flags(spans, q.doc, q.gold_pages)
        row = {f"hit@{k}": metrics.hit_at_k(flags, k) for k in (1, 3, 5, 10)}
        row["mrr@10"] = metrics.reciprocal_rank(flags, 10)
        row["page_recall@5"] = metrics.page_recall_at_k(spans, q.doc, q.gold_pages, 5)
        per_question[q.id] = row
    return {
        "pipeline": pipeline.name,
        "per_question": per_question,
        "summary": summarise(per_question),
        "latency_ms": {
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
        },
    }


def group_hit5(run: dict, questions: list[Question], key) -> dict[str, tuple[int, float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for q in questions:
        if q.id in run["per_question"]:
            groups[key(q)].append(run["per_question"][q.id]["hit@5"])
    return {g: (len(v), float(np.mean(v))) for g, v in groups.items()}


def render_markdown(runs: list[dict], questions: list[Question], config_name: str) -> str:
    n = len(runs[0]["per_question"])
    lines = [
        "# Retrieval experiments",
        "",
        f"Chunking `{config_name}`, {n} answerable questions, 95% bootstrap intervals. "
        f"Dense/BM25 depth {DEPTH}, RRF k={RRF_K}, rerank depth {RERANK_DEPTH}. "
        f"Models: `{MINILM}`, `{BGE}`, `{settings.RAG_RERANK_MODEL}`.",
        "",
        "| Pipeline | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Page recall@5 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        s = r["summary"]
        lines.append(
            f"| {r['pipeline']} | "
            + " | ".join(fmt(s[m]) for m in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr@10", "page_recall@5"))
            + f" | {r['latency_ms']['p50']:.0f} | {r['latency_ms']['p95']:.0f} |"
        )

    base = runs[0]
    ids = list(base["per_question"])
    lines += ["", f"## Paired difference vs `{base['pipeline']}`", "", "| Pipeline | Δ Hit@1 | Δ Hit@5 | Δ MRR@10 |", "|---|---|---|---|"]
    for r in runs[1:]:
        cells = [
            fmt(metrics.paired_bootstrap(
                [base["per_question"][i][m] for i in ids], [r["per_question"][i][m] for i in ids]
            ))
            for m in ("hit@1", "hit@5", "mrr@10")
        ]
        lines.append(f"| {r['pipeline']} | " + " | ".join(cells) + " |")

    for title, key in (("document", lambda q: q.doc), ("question type", lambda q: q.type)):
        grouped = [group_hit5(r, questions, key) for r in runs]
        names = sorted(grouped[0])
        lines += ["", f"## Hit@5 by {title}", "", "| Pipeline | " + " | ".join(f"{g} (n={grouped[0][g][0]})" for g in names) + " |"]
        lines.append("|---|" + "---|" * len(names))
        for r, g in zip(runs, grouped):
            lines.append(f"| {r['pipeline']} | " + " | ".join(f"{g[name][1]:.2f}" for name in names) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--chunk-config", default=f"tok-{settings.RAG_CHUNK_MAX_TOKENS}")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    config = next(c for c in DEFAULT_CONFIGS if c.name == args.chunk_config)
    questions = load_questions()

    corpora = {}
    for model in (MINILM, BGE):
        print(f"[{model}] building corpus ...", flush=True)
        corpora[model] = build_corpus(config, model, use_cache=not args.no_cache, chunk_model=MINILM)
    engine = Engine(corpora)

    runs = []
    for pipeline in PIPELINES:
        print(f"[{pipeline.name}] evaluating ...", flush=True)
        runs.append(run_pipeline(engine, pipeline, questions))

    markdown = render_markdown(runs, questions, config.name)
    print("\n" + markdown)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "experiments.md").write_text(markdown, encoding="utf-8")
    (RESULTS_DIR / "experiments.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print("wrote evaluation/results/experiments.md and .json")


if __name__ == "__main__":
    main()
