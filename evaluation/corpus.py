"""In-memory evaluation corpora built from the source PDFs under a chunking config.

Corpora never touch the database or the FAISS index, so many configurations can
be compared side by side. Chunk text and embeddings are cached on disk, keyed by
the model, the config and the PDF contents, so reruns only embed queries.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from django.conf import settings

from core.chunking import chunk_pages, word_cost
from core.embedding import embed_documents, max_sequence_tokens, token_counts
from core.pdf import extract_pages

from .metrics import Span

CACHE_DIR = Path(__file__).with_name("cache")


@dataclass(frozen=True)
class ChunkConfig:
    """``unit`` is ``"word"`` (one cost unit per word, the legacy behaviour) or ``"token"``."""

    name: str
    max_size: int
    overlap: int
    unit: str


LEGACY = ChunkConfig("legacy-600w", 600, 100, "word")
TOKEN_CONFIGS = [
    ChunkConfig(f"tok-{size}", size, size // 5, "token") for size in (100, 150, 200, 250)
]
DEFAULT_CONFIGS = [LEGACY, *TOKEN_CONFIGS]


@dataclass
class Corpus:
    config: ChunkConfig
    spans: list[Span]
    texts: list[str]
    matrix: np.ndarray

    def rank(self, query_vector: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        """Indices and cosine scores of the top-k chunks (vectors are normalised)."""
        scores = self.matrix @ query_vector.reshape(-1)
        top = np.argsort(-scores)[:k]
        return top.tolist(), scores[top].tolist()


def _pdf_paths(documents_dir: Path) -> list[Path]:
    paths = sorted(documents_dir.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"no PDFs in {documents_dir}")
    return paths


def _cache_key(config: ChunkConfig, model_name: str, chunk_model: str, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([model_name, chunk_model, asdict(config)], sort_keys=True).encode())
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def _chunk_document(pages, config: ChunkConfig, model_name: str):
    if config.unit == "word":
        return chunk_pages(pages, config.max_size, config.overlap, cost_fn=word_cost)
    return chunk_pages(
        pages,
        min(config.max_size, max_sequence_tokens(model_name)),
        config.overlap,
        cost_fn=lambda words: token_counts(words, model_name),
    )


def build_corpus(
    config: ChunkConfig,
    model_name: str,
    documents_dir: Path | None = None,
    use_cache: bool = True,
    chunk_model: str | None = None,
) -> Corpus:
    """Chunk the PDFs and embed them with ``model_name``.

    ``chunk_model`` supplies the tokenizer that sizes the chunks (default: the
    embedding model). Fixing it lets different embedding models be compared on
    identical chunks.
    """
    chunk_model = chunk_model or model_name
    paths = _pdf_paths(Path(documents_dir or settings.RAG_DOCUMENTS_DIR))
    key = _cache_key(config, model_name, chunk_model, paths)
    meta_path, vec_path = CACHE_DIR / f"{key}.json", CACHE_DIR / f"{key}.npy"

    if use_cache and meta_path.exists() and vec_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return Corpus(config, [tuple(s) for s in meta["spans"]], meta["texts"], np.load(vec_path))

    spans: list[Span] = []
    texts: list[str] = []
    for path in paths:
        for chunk in _chunk_document(extract_pages(path), config, chunk_model):
            spans.append((path.stem, chunk.page_start, chunk.page_end))
            texts.append(chunk.text)
    matrix = embed_documents(texts, model_name)

    CACHE_DIR.mkdir(exist_ok=True)
    meta_path.write_text(json.dumps({"spans": spans, "texts": texts}), encoding="utf-8")
    np.save(vec_path, matrix)
    return Corpus(config, spans, texts, matrix)
