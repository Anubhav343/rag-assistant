"""``manage.py search``: print the top retrieved chunks for a query."""
from django.core.management.base import BaseCommand, CommandError

from core.indexing import IndexNotBuilt
from core.retrieval import retrieve


class Command(BaseCommand):
    help = "Run dense retrieval for a query and print the hits."

    def add_arguments(self, parser):
        parser.add_argument("query")
        parser.add_argument("-k", type=int, default=5)

    def handle(self, *args, **opts):
        try:
            hits = retrieve(opts["query"], top_k=opts["k"])
        except IndexNotBuilt as exc:
            raise CommandError(str(exc))
        for rank, hit in enumerate(hits, start=1):
            pages = (
                f"p.{hit.page_start}"
                if hit.page_start == hit.page_end
                else f"pp.{hit.page_start}-{hit.page_end}"
            )
            self.stdout.write(f"{rank}. [{hit.score:.3f}] {hit.document_title} {pages}")
            self.stdout.write(f"   {hit.text[:200]}...")
