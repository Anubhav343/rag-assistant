"""End-to-end ingestion and retrieval tests using a deterministic fake embedder."""
import hashlib
import tempfile
from pathlib import Path
from unittest import mock

import faiss
import numpy as np
import pymupdf
from django.test import TestCase, override_settings

from core import indexing, ingestion, retrieval
from core.embedding import to_bytes
from core.models import Chunk, Document

DIM = 16


def fake_embed(texts):
    rows = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        vector = np.random.default_rng(seed).normal(size=DIM)
        rows.append(vector / np.linalg.norm(vector))
    return np.asarray(rows, dtype="float32")


def make_pdf(path, pages):
    pdf = pymupdf.open()
    for text in pages:
        pdf.new_page().insert_textbox(pymupdf.Rect(40, 40, 550, 800), text, fontsize=10)
    pdf.save(path)
    pdf.close()


def sentence(prefix, n=300):
    return " ".join(f"{prefix}{i}" for i in range(n))


@mock.patch("core.ingestion.embed_documents", fake_embed)
@mock.patch("core.retrieval.embed_query", lambda q: fake_embed([q]))
@mock.patch("core.ingestion.token_counts", lambda words: [1] * len(words))
@mock.patch("core.ingestion.max_sequence_tokens", lambda: 80)
class IngestionTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "documents").mkdir()
        override = override_settings(
            MEDIA_ROOT=self.root,
            RAG_INDEX_PATH=self.root / "index.bin",
            RAG_CHUNK_MAX_TOKENS=60,
            RAG_CHUNK_OVERLAP_TOKENS=10,
        )
        override.enable()
        self.addCleanup(override.disable)

    def add_pdf(self, name, pages):
        make_pdf(self.root / "documents" / name, pages)
        return Document.objects.create(title=name, file=f"documents/{name}")

    def test_ingest_stores_pages_chunks_and_index_entries(self):
        document = self.add_pdf("a.pdf", [sentence("alpha", 120), sentence("beta", 120)])
        result = ingestion.ingest_document(document)
        document.refresh_from_db()
        self.assertFalse(result.skipped)
        self.assertEqual(document.page_count, 2)
        self.assertEqual(document.processing_status, Document.ProcessingStatus.COMPLETED)
        self.assertEqual(document.chunks.count(), result.chunks)
        self.assertLessEqual(max(c.token_count for c in document.chunks.all()), 60)
        self.assertEqual(indexing.load_index().ntotal, result.chunks)

    def test_unchanged_file_is_skipped_and_changed_file_replaces_old_chunks(self):
        document = self.add_pdf("a.pdf", [sentence("alpha", 120)])
        ingestion.ingest_document(document)
        old_ids = set(document.chunks.values_list("id", flat=True))

        self.assertTrue(ingestion.ingest_document(document).skipped)
        self.assertEqual(set(document.chunks.values_list("id", flat=True)), old_ids)

        make_pdf(self.root / "documents" / "a.pdf", [sentence("gamma", 120)])
        result = ingestion.ingest_document(document)
        self.assertFalse(result.skipped)
        new_ids = set(document.chunks.values_list("id", flat=True))
        self.assertTrue(old_ids.isdisjoint(new_ids))
        self.assertEqual(indexing.load_index().ntotal, len(new_ids))
        self.assertTrue(all("gamma" in c.original_text for c in document.chunks.all()))

    def test_retrieval_returns_the_matching_chunk_with_pages(self):
        first = self.add_pdf("a.pdf", [sentence("alpha", 120)])
        second = self.add_pdf("b.pdf", [sentence("beta", 120)])
        ingestion.ingest_document(first)
        ingestion.ingest_document(second)
        target = second.chunks.first()
        hits = retrieval.retrieve(target.original_text, top_k=3)
        self.assertEqual(hits[0].chunk_id, target.id)
        self.assertEqual(hits[0].document_title, "b.pdf")
        self.assertEqual(hits[0].page_start, target.page_start)
        self.assertAlmostEqual(hits[0].score, 1.0, places=4)

    def test_delete_document_removes_its_vectors(self):
        first = self.add_pdf("a.pdf", [sentence("alpha", 120)])
        second = self.add_pdf("b.pdf", [sentence("beta", 120)])
        ingestion.ingest_document(first)
        ingestion.ingest_document(second)
        kept = second.chunks.count()
        ingestion.delete_document(first)
        self.assertEqual(indexing.load_index().ntotal, kept)
        self.assertFalse(Chunk.objects.filter(document_id=first.pk).exists())

    def test_rebuild_index_matches_database(self):
        document = self.add_pdf("a.pdf", [sentence("alpha", 120)])
        ingestion.ingest_document(document)
        (self.root / "index.bin").unlink()
        self.assertEqual(ingestion.rebuild_index(), document.chunks.count())

    def test_legacy_l2_index_file_is_replaced_by_inner_product_index(self):
        legacy = faiss.IndexIDMap(faiss.IndexFlatL2(DIM))
        faiss.write_index(legacy, str(self.root / "index.bin"))
        document = self.add_pdf("a.pdf", [sentence("alpha", 120)])
        result = ingestion.ingest_document(document)
        index = indexing.load_index()
        self.assertEqual(index.metric_type, faiss.METRIC_INNER_PRODUCT)
        self.assertEqual(index.ntotal, result.chunks)

    def test_failed_ingest_marks_document_failed(self):
        document = self.add_pdf("blank.pdf", [""])
        with self.assertRaises(ingestion.IngestError):
            ingestion.ingest_document(document)
        document.refresh_from_db()
        self.assertEqual(document.processing_status, Document.ProcessingStatus.FAILED)

    def test_embeddings_round_trip_through_the_database(self):
        document = self.add_pdf("a.pdf", [sentence("alpha", 120)])
        ingestion.ingest_document(document)
        chunk = document.chunks.first()
        expected = to_bytes(fake_embed([chunk.original_text])[0])
        self.assertEqual(bytes(chunk.embedding), expected)
