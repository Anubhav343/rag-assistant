"""Django admin registration for documents and chunks."""
from django.contrib import admin

from .models import Chunk, Document


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ('title', 'page_count', 'uploaded_at', 'processing_status')
    readonly_fields = ('file_hash', 'page_count', 'processing_status')


@admin.register(Chunk)
class ChunkAdmin(admin.ModelAdmin):
    list_display = ('document', 'chunk_index', 'page_start', 'page_end', 'token_count')
    list_filter = ('document',)
    exclude = ('embedding',)
    readonly_fields = ('document', 'chunk_index', 'page_start', 'page_end', 'token_count', 'embedding_model')
