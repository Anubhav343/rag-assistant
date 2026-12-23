"""Unit tests for BM25 scoring, tokenisation and reciprocal rank fusion."""
from django.test import SimpleTestCase

from core.bm25 import BM25, tokenize
from core.fusion import reciprocal_rank_fusion


class TokenizeTests(SimpleTestCase):
    def test_lowercases_and_splits_on_punctuation(self):
        self.assertEqual(tokenize("Hello, World-wide!"), ["hello", "world", "wide"])

    def test_thousands_separator_is_removed_but_list_commas_are_kept(self):
        self.assertEqual(tokenize("revenue 115,186 million"), ["revenue", "115186", "million"])
        self.assertEqual(tokenize("a,b 1,2"), ["a", "b", "1", "2"])


class BM25Tests(SimpleTestCase):
    def setUp(self):
        docs = ["the cat sat on the mat", "dogs chase cats", "revenue grew 115186 million", "the the the the"]
        self.bm25 = BM25([tokenize(d) for d in docs])

    def test_rare_matching_term_ranks_its_document_first(self):
        self.assertEqual(self.bm25.rank(tokenize("revenue 115,186"), 3)[0], 2)

    def test_unmatched_query_returns_nothing(self):
        self.assertEqual(self.bm25.rank(["zebra"], 5), [])

    def test_term_frequency_saturates(self):
        scores = self.bm25.scores(["the"])
        self.assertGreater(scores[3], scores[0])
        self.assertLess(scores[3], 3 * scores[0])

    def test_repeated_query_terms_do_not_inflate_scores(self):
        self.assertEqual(list(self.bm25.scores(["cat"])), list(self.bm25.scores(["cat", "cat"])))

    def test_k_limits_results(self):
        self.assertEqual(len(self.bm25.rank(["the"], 1)), 1)


class FusionTests(SimpleTestCase):
    def test_item_ranked_well_in_both_lists_wins(self):
        fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
        self.assertEqual([i for i, _ in fused][:2], [1, 3])

    def test_scores_follow_formula(self):
        fused = dict(reciprocal_rank_fusion([["a"], ["a"]], k=60))
        self.assertAlmostEqual(fused["a"], 2 / 61)

    def test_top_n_truncates_and_item_in_one_list_is_kept(self):
        fused = reciprocal_rank_fusion([[1, 2], [9]], top_n=3)
        self.assertEqual(len(fused), 3)
        self.assertIn(9, [i for i, _ in fused])

    def test_empty_input(self):
        self.assertEqual(reciprocal_rank_fusion([]), [])
