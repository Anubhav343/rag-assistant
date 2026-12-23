"""URL routes for the core app."""
from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("upload/", views.upload, name="upload"),
    path("documents/<int:pk>/delete/", views.remove, name="remove"),
]
