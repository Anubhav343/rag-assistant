"""HTTP views: question page, document upload and deletion."""
import hashlib
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.core.files.storage import default_storage
from django.db.models import Count
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .generation import GenerationError
from .indexing import IndexNotBuilt
from .ingestion import delete_document, ingest_document
from .models import Document
from .qa import answer_question


def index(request):
    context = {"question": "", "answer": None, "error": None}
    if request.method == "POST":
        context["question"] = request.POST.get("question", "").strip()
        if context["question"]:
            try:
                context["answer"] = answer_question(context["question"])
            except IndexNotBuilt as exc:
                context["error"] = str(exc)
            except GenerationError as exc:
                context["error"] = f"The language model call failed: {exc}"
    context["documents"] = Document.objects.annotate(chunk_count=Count("chunks")).order_by("-uploaded_at")
    return render(request, "core/index.html", context)


@require_POST
def upload(request):
    uploaded = request.FILES.get("document")
    if uploaded is None:
        messages.error(request, "Choose a PDF to upload.")
        return redirect("index")
    head = uploaded.read(5)
    uploaded.seek(0)
    if not uploaded.name.lower().endswith(".pdf") or head != b"%PDF-":
        messages.error(request, "Only PDF files are supported.")
        return redirect("index")
    if uploaded.size > settings.MAX_UPLOAD_MB * 1024 * 1024:
        messages.error(request, f"File exceeds the {settings.MAX_UPLOAD_MB} MB limit.")
        return redirect("index")

    digest = hashlib.sha256()
    for block in uploaded.chunks():
        digest.update(block)
    if Document.objects.filter(
        file_hash=digest.hexdigest(), processing_status=Document.ProcessingStatus.COMPLETED
    ).exists():
        messages.info(request, "This file is already indexed.")
        return redirect("index")

    title = request.POST.get("title", "").strip() or Path(uploaded.name).stem
    document = Document.objects.create(title=title, file=uploaded)
    try:
        result = ingest_document(document)
    except Exception as exc:  # any ingest failure is shown to the user; status is already FAILED
        messages.error(request, f"Could not index {title}: {exc}")
    else:
        messages.success(request, f"Indexed {title}: {result.pages} pages, {result.chunks} chunks.")
    return redirect("index")


@require_POST
def remove(request, pk):
    document = get_object_or_404(Document, pk=pk)
    title, stored_name = document.title, document.file.name
    delete_document(document)
    default_storage.delete(stored_name)
    messages.success(request, f"Deleted {title}.")
    return redirect("index")
