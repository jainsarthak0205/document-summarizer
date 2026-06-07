"""Bundled sample document loader."""

from __future__ import annotations

from importlib import resources


def load_bundled_document() -> str:
    """Return the bundled sample article (an explainer about the James Webb Space Telescope)."""
    return resources.files("summarizer.data").joinpath("sample_article.txt").read_text(encoding="utf-8")
