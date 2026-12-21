"""``manage.py ingest``: register PDFs as documents and (re)index the changed ones."""
import shutil
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.ingestion import ingest_document, rebuild_index
from core.models import Document


class Command(BaseCommand):
    help = "Ingest PDFs (default: every PDF in the documents directory)."

    def add_arguments(self, parser):
        parser.add_argument("paths", nargs="*", help="PDF files to ingest.")
        parser.add_argument("--force", action="store_true", help="Re-ingest even if unchanged.")
        parser.add_argument("--rebuild-index", action="store_true", help="Rebuild FAISS from stored embeddings.")

    def handle(self, *args, **opts):
        docs_dir = Path(settings.RAG_DOCUMENTS_DIR)
        paths = [Path(p) for p in opts["paths"]] or sorted(docs_dir.glob("*.pdf"))
        if not paths:
            raise CommandError(f"no PDFs found in {docs_dir}")

        for path in paths:
            if not path.is_file():
                raise CommandError(f"not a file: {path}")
            document = self._register(path, docs_dir)
            result = ingest_document(document, force=opts["force"])
            if result.skipped:
                self.stdout.write(f"{document.title}: unchanged, skipped")
            else:
                self.stdout.write(
                    f"{document.title}: {result.pages} pages -> {result.chunks} chunks "
                    f"(mean {result.mean_tokens:.0f} tokens) in {result.seconds:.1f}s"
                )

        if opts["rebuild_index"]:
            self.stdout.write(f"index rebuilt: {rebuild_index()} vectors")

    @staticmethod
    def _register(path: Path, docs_dir: Path) -> Document:
        target = docs_dir / path.name
        if path.resolve() != target.resolve():
            shutil.copy2(path, target)
        document, _ = Document.objects.get_or_create(
            file=f"documents/{path.name}", defaults={"title": path.stem}
        )
        return document
