"""Unit tests for token-budgeted, page-aware chunking."""
from django.test import SimpleTestCase

from core.chunking import chunk_pages, word_cost


def pages_of(*word_counts):
    """Build pages whose words are unique, numbered tokens w0, w1, ..."""
    pages, n = [], 0
    for page_number, count in enumerate(word_counts, start=1):
        pages.append((page_number, " ".join(f"w{n + i}" for i in range(count))))
        n += count
    return pages


class ChunkPagesTests(SimpleTestCase):
    def test_empty_input_yields_no_chunks(self):
        self.assertEqual(chunk_pages([], 10, 2), [])
        self.assertEqual(chunk_pages([(1, "   ")], 10, 2), [])

    def test_budget_is_respected_and_overlap_is_exact(self):
        chunks = chunk_pages(pages_of(100), max_tokens=20, overlap_tokens=5)
        for chunk in chunks:
            self.assertLessEqual(chunk.token_count, 20)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous.text.split()[-5:], current.text.split()[:5])

    def test_every_word_is_covered(self):
        chunks = chunk_pages(pages_of(57), max_tokens=10, overlap_tokens=3)
        seen = {w for c in chunks for w in c.text.split()}
        self.assertEqual(seen, {f"w{i}" for i in range(57)})

    def test_no_redundant_tail_chunk(self):
        chunks = chunk_pages(pages_of(20), max_tokens=10, overlap_tokens=4)
        last, before = chunks[-1].text.split(), chunks[-2].text.split()
        self.assertFalse(set(last) <= set(before))

    def test_page_ranges_follow_words(self):
        chunks = chunk_pages(pages_of(10, 10), max_tokens=8, overlap_tokens=0)
        self.assertEqual((chunks[0].page_start, chunks[0].page_end), (1, 1))
        spanning = [c for c in chunks if c.page_start != c.page_end]
        self.assertEqual([(c.page_start, c.page_end) for c in spanning], [(1, 2)])
        self.assertEqual(chunks[-1].page_end, 2)

    def test_oversized_word_becomes_its_own_chunk_and_progress_is_made(self):
        pages = [(1, "a b HUGE c d")]
        cost = lambda words: [50 if w == "HUGE" else 1 for w in words]
        chunks = chunk_pages(pages, max_tokens=10, overlap_tokens=2, cost_fn=cost)
        self.assertIn("HUGE", [c.text for c in chunks if c.token_count == 50][0])
        self.assertEqual(chunks[-1].text.split()[-1], "d")

    def test_unit_cost_reproduces_legacy_word_windows(self):
        words = [f"w{i}" for i in range(1500)]
        chunks = chunk_pages([(1, " ".join(words))], 600, 100, word_cost)
        for i, chunk in enumerate(chunks[:-1]):
            self.assertEqual(chunk.text.split(), words[i * 500 : i * 500 + 600])

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            chunk_pages(pages_of(5), max_tokens=0, overlap_tokens=0)
        with self.assertRaises(ValueError):
            chunk_pages(pages_of(5), max_tokens=5, overlap_tokens=5)
        with self.assertRaises(ValueError):
            chunk_pages(pages_of(5), 5, 1, cost_fn=lambda words: [1])
