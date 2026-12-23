"""Tests for hybrid retrieval: fusion of dense and BM25 results and the BM25 cache."""
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
from django.test import TestCase, override_settings

from core import indexing, retrieval
from core.bm25 import BM25
from core.embedding import to_bytes
from core.models import Chunk, Document

QUERY_VECTOR = np.array([[1, 0, 0, 0]], dtype="float32")


def unit(i):
    vector = np.zeros(4, dtype="float32")
    vector[i] = 1
    return vector


@mock.patch("core.retrieval.embed_query", lambda q: QUERY_VECTOR)
class HybridRetrievalTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        override = override_settings(RAG_INDEX_PATH=Path(tmp.name) / "index.bin", RAG_RETRIEVAL_MODE="hybrid")
        override.enable()
        self.addCleanup(override.disable)
        retrieval._lexical_cache = None

        self.document = Document.objects.create(title="Report", file="documents/report.pdf")
        self.generic = self.add_chunk(0, "general overview of the company", unit(0))
        self.numeric = self.add_chunk(1, "data center revenue 115,186 million", unit(1))
        self.other = self.add_chunk(2, "unrelated gardening notes", unit(2))
        indexing.rebuild(
            [c.id for c in (self.generic, self.numeric, self.other)],
            np.vstack([unit(0), unit(1), unit(2)]),
        )

    def add_chunk(self, index, text, vector):
        return Chunk.objects.create(
            document=self.document,
            chunk_index=index,
            page_start=index + 1,
            page_end=index + 1,
            token_count=5,
            original_text=text,
            embedding=to_bytes(vector),
            embedding_model="fake",
        )

    def test_lexical_match_outranks_a_dense_only_match_in_hybrid_mode(self):
        hits = retrieval.retrieve("data center 115,186", top_k=3)
        self.assertEqual(hits[0].chunk_id, self.numeric.id)
        self.assertIsNotNone(hits[0].fusion_score)

    def test_dense_mode_ignores_bm25(self):
        hits = retrieval.retrieve("data center 115,186", top_k=3, mode="dense")
        self.assertEqual(hits[0].chunk_id, self.generic.id)
        self.assertTrue(all(h.fusion_score is None for h in hits))

    def test_score_is_cosine_similarity_for_every_hit(self):
        by_id = {h.chunk_id: h for h in retrieval.retrieve("data center 115,186", top_k=3)}
        self.assertAlmostEqual(by_id[self.generic.id].score, 1.0, places=5)
        self.assertAlmostEqual(by_id[self.numeric.id].score, 0.0, places=5)

    def test_top_k_limits_results_and_unknown_mode_is_rejected(self):
        self.assertEqual(len(retrieval.retrieve("data center", top_k=1)), 1)
        with self.assertRaises(ValueError):
            retrieval.retrieve("data center", mode="sparse")

    def test_query_with_no_lexical_match_falls_back_to_dense_order(self):
        hits = retrieval.retrieve("zebra", top_k=3)
        self.assertEqual(hits[0].chunk_id, self.generic.id)

    def test_bm25_index_is_rebuilt_only_when_the_chunk_set_changes(self):
        with mock.patch("core.retrieval.BM25", wraps=BM25) as build:
            retrieval.retrieve("data center")
            retrieval.retrieve("revenue")
            self.assertEqual(build.call_count, 1)

            added = self.add_chunk(3, "fresh text", unit(3))
            retrieval.retrieve("revenue")
            self.assertEqual(build.call_count, 2)

            added.delete()
            retrieval.retrieve("revenue")
            self.assertEqual(build.call_count, 3)
