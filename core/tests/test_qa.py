"""Tests for the question-answering orchestration with retrieval and generation mocked."""
from unittest import mock

from django.test import SimpleTestCase, override_settings

from core import qa
from core.generation import REFUSAL, GenerationError
from core.retrieval import RetrievedChunk


def hit(chunk_id, score, text="Some text."):
    return RetrievedChunk(chunk_id, 1, "Report", chunk_id, chunk_id, text, score)


@override_settings(RAG_MIN_SCORE=0.3, RAG_TOP_K=5)
class AnswerQuestionTests(SimpleTestCase):
    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            qa.answer_question("   ")

    def test_no_hits_refuses_without_calling_the_model(self):
        with mock.patch("core.qa.retrieve", return_value=[]), \
                mock.patch("core.qa.generate") as generate:
            answer = qa.answer_question("q")
        generate.assert_not_called()
        self.assertTrue(answer.refused)
        self.assertEqual(answer.refusal_reason, "low_relevance")
        self.assertEqual(answer.text, REFUSAL)

    def test_hits_below_threshold_refuse_without_calling_the_model(self):
        with mock.patch("core.qa.retrieve", return_value=[hit(1, 0.29)]), \
                mock.patch("core.qa.generate") as generate:
            answer = qa.answer_question("q")
        generate.assert_not_called()
        self.assertEqual(answer.refusal_reason, "low_relevance")

    def test_answer_marks_cited_sources_and_keeps_weaker_hits_when_the_best_passes(self):
        hits = [hit(1, 0.8, "first"), hit(2, 0.5, "second"), hit(3, 0.1, "weak")]
        with mock.patch("core.qa.retrieve", return_value=hits), \
                mock.patch("core.qa.generate", return_value="It was 10 [2].") as generate:
            answer = qa.answer_question("q")
        self.assertIn("second", generate.call_args.args[0])
        self.assertIn("weak", generate.call_args.args[0])
        self.assertFalse(answer.refused)
        self.assertEqual([s.number for s in answer.sources], [1, 2, 3])
        self.assertEqual([s.cited for s in answer.sources], [False, True, False])
        self.assertEqual(answer.sources[1].pages, "p.2")

    def test_model_refusal_is_reported_and_cites_nothing(self):
        with mock.patch("core.qa.retrieve", return_value=[hit(1, 0.8)]), \
                mock.patch("core.qa.generate", return_value=REFUSAL):
            answer = qa.answer_question("q")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.refusal_reason, "model_refusal")
        self.assertFalse(any(s.cited for s in answer.sources))

    def test_generation_errors_propagate(self):
        with mock.patch("core.qa.retrieve", return_value=[hit(1, 0.8)]), \
                mock.patch("core.qa.generate", side_effect=GenerationError("down")):
            with self.assertRaises(GenerationError):
                qa.answer_question("q")

    def test_explicit_parameters_override_settings(self):
        with mock.patch("core.qa.retrieve", return_value=[hit(1, 0.5)]) as retrieve, \
                mock.patch("core.qa.generate", return_value="ok [1]"):
            answer = qa.answer_question("q", top_k=2, min_score=0.6)
        retrieve.assert_called_once_with("q", 2)
        self.assertEqual(answer.refusal_reason, "low_relevance")
