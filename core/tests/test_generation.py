"""Tests for prompt building, citation parsing, refusal detection and Gemini retries."""
from unittest import mock

from django.test import SimpleTestCase, override_settings

from core import generation
from core.retrieval import RetrievedChunk


def chunk(title="Report", start=5, end=5, text="Revenue was 10."):
    return RetrievedChunk(1, 1, title, start, end, text, 0.9)


class PromptTests(SimpleTestCase):
    def test_sources_are_numbered_with_title_and_pages(self):
        prompt = generation.build_prompt("What?", [chunk(), chunk("Other", 2, 3, "Second.")])
        self.assertIn("[1] Report, p.5\nRevenue was 10.", prompt)
        self.assertIn("[2] Other, pp.2-3\nSecond.", prompt)
        self.assertTrue(prompt.endswith("Question: What?"))


class CitationTests(SimpleTestCase):
    def test_single_grouped_and_adjacent_citations(self):
        self.assertEqual(generation.parse_citations("A [1]. B [2, 3]. C [3][4].", 4), {1, 2, 3, 4})

    def test_out_of_range_and_non_citations_are_ignored(self):
        self.assertEqual(generation.parse_citations("A [0] [9] [x] (1)", 3), set())

    def test_refusal_detection(self):
        self.assertTrue(generation.is_refusal(generation.REFUSAL))
        self.assertTrue(generation.is_refusal("  i cannot answer this based on the provided documents"))
        self.assertFalse(generation.is_refusal("Revenue was 10 [1]."))


class FakeResponse:
    def __init__(self, text):
        self.text = text


def api_error(code):
    from google.genai import errors

    return errors.APIError(code, {"error": {"message": "boom", "status": "TEST"}})


@override_settings(GEMINI_API_KEY="test-key", GEMINI_MODEL="m", GEMINI_MAX_ATTEMPTS=3)
class GenerateTests(SimpleTestCase):
    def run_generate(self, side_effects):
        client = mock.Mock()
        client.models.generate_content.side_effect = side_effects
        with mock.patch("google.genai.Client", return_value=client), \
                mock.patch("core.generation.time.sleep") as sleep:
            try:
                return generation.generate("prompt"), client.models, sleep
            except generation.GenerationError as exc:
                return exc, client.models, sleep

    def test_returns_stripped_text(self):
        result, _, _ = self.run_generate([FakeResponse("  Answer [1]. ")])
        self.assertEqual(result, "Answer [1].")

    def test_transient_errors_are_retried_with_backoff(self):
        result, model, sleep = self.run_generate([api_error(429), FakeResponse("ok")])
        self.assertEqual(result, "ok")
        self.assertEqual(model.generate_content.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_retries_are_bounded(self):
        result, model, _ = self.run_generate([api_error(503)] * 3)
        self.assertIsInstance(result, generation.GenerationError)
        self.assertEqual(model.generate_content.call_count, 3)

    def test_client_errors_are_not_retried(self):
        result, model, _ = self.run_generate([api_error(400)])
        self.assertIsInstance(result, generation.GenerationError)
        self.assertIn("400", str(result))
        self.assertEqual(model.generate_content.call_count, 1)

    def test_unexpected_errors_are_wrapped(self):
        result, _, _ = self.run_generate([OSError("network down")])
        self.assertIsInstance(result, generation.GenerationError)

    def test_response_without_text_is_an_error(self):
        result, _, _ = self.run_generate([FakeResponse(None)])
        self.assertIsInstance(result, generation.GenerationError)

    def test_empty_response_is_an_error(self):
        result, _, _ = self.run_generate([FakeResponse("   ")])
        self.assertIsInstance(result, generation.GenerationError)

    @override_settings(GEMINI_API_KEY="")
    def test_missing_api_key_is_an_error(self):
        with self.assertRaises(generation.GenerationError):
            generation.generate("prompt")
