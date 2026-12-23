"""``manage.py list_models``: list Gemini models the configured API key can call for text generation."""
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from google import genai


class Command(BaseCommand):
    help = "Print Gemini model names that support generateContent."

    def handle(self, *args, **opts):
        if not settings.GEMINI_API_KEY:
            raise CommandError("GEMINI_API_KEY is not set")
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        for model in client.models.list():
            if "generateContent" in (model.supported_actions or []):
                self.stdout.write(model.name.removeprefix("models/"))
