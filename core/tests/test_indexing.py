"""Tests for the persistent FAISS wrapper."""
import tempfile
from pathlib import Path

import faiss
import numpy as np
from django.test import SimpleTestCase, override_settings

from core import indexing


def unit_vectors(n, dim=8, seed=0):
    m = np.random.default_rng(seed).normal(size=(n, dim)).astype("float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)


class IndexingTests(SimpleTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        override = override_settings(RAG_INDEX_PATH=Path(tmp.name) / "index.bin")
        override.enable()
        self.addCleanup(override.disable)

    def test_search_without_index_raises(self):
        with self.assertRaises(indexing.IndexNotBuilt):
            indexing.search(unit_vectors(1), 3)

    def test_added_vectors_are_found_by_id_and_persist(self):
        vectors = unit_vectors(5)
        indexing.rebuild([10, 20, 30, 40, 50], vectors)
        hits = indexing.search(vectors[2:3], 2)
        self.assertEqual(hits[0][0], 30)
        self.assertAlmostEqual(hits[0][1], 1.0, places=5)
        indexing.add_vectors([60], unit_vectors(1, seed=1))
        self.assertEqual(indexing.load_index().ntotal, 6)

    def test_removed_ids_disappear_from_results(self):
        vectors = unit_vectors(4)
        indexing.rebuild([1, 2, 3, 4], vectors)
        self.assertEqual(indexing.remove_ids([2, 3]), 2)
        returned = {i for i, _ in indexing.search(vectors[1:2], 4)}
        self.assertEqual(returned, {1, 4})

    def test_k_larger_than_index_returns_only_real_hits(self):
        indexing.rebuild([7, 8], unit_vectors(2))
        self.assertEqual(len(indexing.search(unit_vectors(1, seed=3), 10)), 2)

    def test_index_with_another_metric_is_treated_as_missing(self):
        legacy = faiss.IndexIDMap(faiss.IndexFlatL2(8))
        legacy.add_with_ids(unit_vectors(2), np.array([1, 2], dtype="int64"))
        faiss.write_index(legacy, indexing.index_path())
        self.assertIsNone(indexing.load_index())
        with self.assertRaises(indexing.IndexNotBuilt):
            indexing.search(unit_vectors(1), 1)

    def test_dimension_mismatch_is_rejected(self):
        indexing.rebuild([1], unit_vectors(1, dim=8))
        with self.assertRaises(ValueError):
            indexing.add_vectors([2], unit_vectors(1, dim=4))
        with self.assertRaises(ValueError):
            indexing.search(unit_vectors(1, dim=4), 1)
