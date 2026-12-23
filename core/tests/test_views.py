"""Tests for the question page, upload validation and deletion."""
import tempfile
from pathlib import Path
from unittest import mock

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from core.generation import GenerationError
from core.indexing import IndexNotBuilt
from core.ingestion import IngestResult
from core.models import Document
from core.qa import Answer, Source


def sample_answer():
    source = Source(1, "Report", 4, 4, "p.4", "Revenue text.", 0.82, True)
    return Answer("q?", "Revenue was 10 [1].", False, None, [source], 12.0, 340.0)


def pdf_upload(name="a.pdf", body=b"%PDF-1.4 fake"):
    return SimpleUploadedFile(name, body, content_type="application/pdf")


class TempStorageMixin:
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "documents").mkdir()
        override = override_settings(MEDIA_ROOT=self.root, RAG_INDEX_PATH=self.root / "index.bin")
        override.enable()
        self.addCleanup(override.disable)


class IndexPageTests(TempStorageMixin, TestCase):
    def test_get_lists_documents(self):
        Document.objects.create(title="Annual Report", file="documents/x.pdf")
        response = self.client.get(reverse("index"))
        self.assertContains(response, "Annual Report")

    def test_asking_renders_answer_sources_and_timings(self):
        with mock.patch("core.views.answer_question", return_value=sample_answer()):
            response = self.client.post(reverse("index"), {"question": "q?"})
        self.assertContains(response, "Revenue was 10 [1].")
        self.assertContains(response, "Report, p.4")
        self.assertContains(response, "cited")

    def test_refusal_reason_is_shown(self):
        for reason, expected in (
            ("low_relevance", "Declined before generation"),
            ("model_refusal", "Declined by the model"),
        ):
            refused = Answer("q?", "I cannot answer this based on the provided documents.", True, reason)
            with mock.patch("core.views.answer_question", return_value=refused):
                response = self.client.post(reverse("index"), {"question": "q?"})
            self.assertContains(response, expected)

    def test_missing_index_is_shown_as_an_error(self):
        with mock.patch("core.views.answer_question", side_effect=IndexNotBuilt("no index")):
            response = self.client.post(reverse("index"), {"question": "q?"})
        self.assertContains(response, "no index")

    def test_generation_failure_is_shown_as_an_error(self):
        with mock.patch("core.views.answer_question", side_effect=GenerationError("quota")):
            response = self.client.post(reverse("index"), {"question": "q?"})
        self.assertContains(response, "quota")


class UploadTests(TempStorageMixin, TestCase):
    def upload(self, file, **extra):
        return self.client.post(reverse("upload"), {"document": file, **extra}, follow=True)

    def test_rejects_non_pdf_extension_and_bad_magic_bytes(self):
        self.upload(pdf_upload("notes.txt"))
        self.upload(pdf_upload("fake.pdf", b"hello world"))
        self.assertEqual(Document.objects.count(), 0)

    @override_settings(MAX_UPLOAD_MB=0)
    def test_rejects_oversized_files(self):
        self.upload(pdf_upload())
        self.assertEqual(Document.objects.count(), 0)

    def test_valid_pdf_is_saved_and_ingested(self):
        result = IngestResult(document_id=1, skipped=False, pages=3, chunks=7)
        with mock.patch("core.views.ingest_document", return_value=result) as ingest:
            response = self.upload(pdf_upload("Annual Report.pdf"), title="")
        document = Document.objects.get()
        self.assertEqual(document.title, "Annual Report")
        ingest.assert_called_once_with(document)
        self.assertContains(response, "7 chunks")

    def test_ingest_failure_is_reported_and_document_kept_for_retry(self):
        with mock.patch("core.views.ingest_document", side_effect=RuntimeError("bad pdf")):
            response = self.upload(pdf_upload())
        self.assertContains(response, "bad pdf")
        self.assertEqual(Document.objects.count(), 1)

    def test_already_indexed_content_is_not_ingested_again(self):
        import hashlib

        body = b"%PDF-1.4 same content"
        Document.objects.create(
            title="Existing",
            file="documents/e.pdf",
            file_hash=hashlib.sha256(body).hexdigest(),
            processing_status=Document.ProcessingStatus.COMPLETED,
        )
        with mock.patch("core.views.ingest_document") as ingest:
            response = self.upload(pdf_upload("copy.pdf", body))
        ingest.assert_not_called()
        self.assertEqual(Document.objects.count(), 1)
        self.assertContains(response, "already indexed")


class RemoveTests(TempStorageMixin, TestCase):
    def test_delete_removes_row_and_file(self):
        stored = self.root / "documents" / "a.pdf"
        stored.write_bytes(b"%PDF-1.4")
        document = Document.objects.create(title="A", file="documents/a.pdf")
        response = self.client.post(reverse("remove", args=[document.pk]), follow=True)
        self.assertFalse(Document.objects.exists())
        self.assertFalse(stored.exists())
        self.assertContains(response, "Deleted A")

    def test_delete_requires_post_and_existing_document(self):
        self.assertEqual(self.client.get(reverse("remove", args=[1])).status_code, 405)
        self.assertEqual(self.client.post(reverse("remove", args=[999])).status_code, 404)
