"""Unit tests for retrieval metrics and gold-set validation."""
from django.test import SimpleTestCase

from evaluation import metrics
from evaluation.dataset import Question, load_questions, validate


class RelevanceTests(SimpleTestCase):
    def test_span_must_match_document_and_intersect_gold_page(self):
        self.assertTrue(metrics.is_relevant(("A", 3, 5), "A", [5]))
        self.assertFalse(metrics.is_relevant(("A", 3, 5), "A", [6]))
        self.assertFalse(metrics.is_relevant(("B", 3, 5), "A", [4]))

    def test_hit_and_reciprocal_rank(self):
        flags = [False, False, True, False]
        self.assertEqual(metrics.hit_at_k(flags, 2), 0.0)
        self.assertEqual(metrics.hit_at_k(flags, 3), 1.0)
        self.assertAlmostEqual(metrics.reciprocal_rank(flags), 1 / 3)
        self.assertEqual(metrics.reciprocal_rank([False] * 5), 0.0)

    def test_reciprocal_rank_respects_cutoff(self):
        self.assertEqual(metrics.reciprocal_rank([False, False, True], k=2), 0.0)

    def test_page_recall_counts_distinct_gold_pages_covered(self):
        ranked = [("A", 1, 2), ("A", 2, 3), ("B", 9, 9)]
        self.assertAlmostEqual(metrics.page_recall_at_k(ranked, "A", [2, 3, 7], 2), 2 / 3)
        self.assertAlmostEqual(metrics.page_recall_at_k(ranked, "A", [2, 3, 7], 1), 1 / 3)

    def test_page_recall_rejects_empty_gold(self):
        with self.assertRaises(ValueError):
            metrics.page_recall_at_k([], "A", [], 5)


class BootstrapTests(SimpleTestCase):
    def test_interval_brackets_mean_and_is_deterministic(self):
        values = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
        mean, lo, hi = metrics.bootstrap_ci(values)
        self.assertAlmostEqual(mean, 0.7)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertEqual((mean, lo, hi), metrics.bootstrap_ci(values))

    def test_constant_values_give_degenerate_interval(self):
        self.assertEqual(metrics.bootstrap_ci([0.5] * 8), (0.5, 0.5, 0.5))

    def test_paired_difference_excludes_zero_for_consistent_gain(self):
        a = [0.0] * 20
        b = [1.0] * 20
        mean, lo, hi = metrics.paired_bootstrap(a, b)
        self.assertEqual((mean, lo, hi), (1.0, 1.0, 1.0))


class ThresholdSweepTests(SimpleTestCase):
    def test_kept_and_refused_rates(self):
        rows = metrics.threshold_sweep([0.5, 0.6, 0.7, 0.4], [0.2, 0.45], [0.3, 0.5])
        low, high = rows
        self.assertEqual((low["answerable_kept"], low["unanswerable_refused"]), (1.0, 0.5))
        self.assertEqual((high["answerable_kept"], high["unanswerable_refused"]), (0.75, 1.0))
        self.assertAlmostEqual(high["balanced_accuracy"], 0.875)


class GoldSetTests(SimpleTestCase):
    def test_shipped_questions_are_well_formed(self):
        questions = load_questions()
        self.assertEqual(len({q.id for q in questions}), len(questions))
        for q in questions:
            if q.answerable:
                self.assertTrue(q.doc and q.gold_pages and q.evidence, q.id)
            else:
                self.assertTrue(q.absent_terms and not q.gold_pages, q.id)

    def _q(self, **kw):
        base = dict(id="q", question="?", doc="D", gold_pages=(1,), evidence=("alpha",),
                    absent_terms=(), type="fact", answerable=True)
        base.update(kw)
        return Question(**base)

    def test_validate_accepts_matching_evidence_with_odd_whitespace(self):
        pages = {"D": {1: "the  alpha\nbeta"}}
        self.assertEqual(validate([self._q(evidence=("alpha beta",))], pages), [])

    def test_validate_flags_missing_evidence_and_present_absent_term(self):
        pages = {"D": {1: "nothing here"}}
        self.assertTrue(validate([self._q()], pages))
        unanswerable = self._q(id="u", doc=None, gold_pages=(), evidence=(), absent_terms=("here",), answerable=False)
        self.assertTrue(any("absent term" in p for p in validate([unanswerable], pages)))
