"""Add page/token metadata to chunks, store embeddings as binary, track page counts.

Existing chunks were produced by the old word-based chunker and carry JSON
embeddings, so they are discarded and their documents are marked for re-ingestion.
"""
from django.db import migrations, models


def discard_stale_chunks(apps, schema_editor):
    Chunk = apps.get_model('core', 'Chunk')
    Document = apps.get_model('core', 'Document')
    Chunk.objects.all().delete()
    Document.objects.update(processing_status='PENDING', file_hash='')


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0003_chunk_embedding'),
    ]

    operations = [
        migrations.RunPython(discard_stale_chunks, migrations.RunPython.noop),
        migrations.RemoveField(
            model_name='chunk',
            name='embedding',
        ),
        migrations.AddField(
            model_name='chunk',
            name='embedding',
            field=models.BinaryField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='chunk',
            name='embedding_model',
            field=models.CharField(blank=True, max_length=128),
        ),
        migrations.AddField(
            model_name='chunk',
            name='page_start',
            field=models.PositiveIntegerField(default=1),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name='chunk',
            name='page_end',
            field=models.PositiveIntegerField(default=1),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name='chunk',
            name='token_count',
            field=models.PositiveIntegerField(default=0),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name='document',
            name='page_count',
            field=models.PositiveIntegerField(default=0),
        ),
    ]
