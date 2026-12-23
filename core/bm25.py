"""Okapi BM25 lexical scoring over an in-memory corpus.

Pure Python and numpy with no Django or model dependencies. Tokenisation
lowercases, splits on non-word characters and strips thousands separators so
that ``115,186`` in a question matches ``115,186`` in a table.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

import numpy as np

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(_THOUSANDS.sub("", text.lower()))


class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(documents)
        self.doc_len = np.array([len(d) for d in documents], dtype=np.float64)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, tokens in enumerate(documents):
            for term, freq in Counter(tokens).items():
                postings.setdefault(term, []).append((doc_id, freq))
        self._postings = {
            term: (np.array([d for d, _ in rows]), np.array([f for _, f in rows], dtype=np.float64))
            for term, rows in postings.items()
        }

    def _idf(self, doc_freq: int) -> float:
        return math.log(1 + (self.n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        """BM25 score of every document for the query; zero where no term matches."""
        out = np.zeros(self.n_docs)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avg_len or 1.0))
        for term in set(query_tokens):
            posting = self._postings.get(term)
            if posting is None:
                continue
            ids, freqs = posting
            out[ids] += self._idf(len(ids)) * freqs * (self.k1 + 1) / (freqs + norm[ids])
        return out

    def rank(self, query_tokens: Sequence[str], k: int) -> list[int]:
        """Indices of the top-k documents with a positive score, best first."""
        scores = self.scores(query_tokens)
        top = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in top if scores[i] > 0]
