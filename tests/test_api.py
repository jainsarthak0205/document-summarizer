"""FastAPI tests for the summarizer."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from summarizer.api import app
from summarizer import load_bundled_document


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info(client):
    body = client.get("/info").json()
    assert "textrank" in body["methods"]
    assert "tfidf_centroid" in body["methods"]
    assert body["bundled_sentence_count"] > 3


def test_summarize_textrank(client):
    doc = load_bundled_document()
    r = client.post("/summarize", json={"text": doc, "n_sentences": 3})
    assert r.status_code == 200
    payload = r.json()
    assert payload["method"] == "textrank"
    assert payload["n_sentences"] == 3
    assert len(payload["sentences"]) == 3
    assert payload["text"]


def test_summarize_tfidf_centroid(client):
    doc = load_bundled_document()
    r = client.post(
        "/summarize",
        json={"text": doc, "method": "tfidf_centroid", "n_sentences": 2},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["method"] == "tfidf_centroid"
    assert payload["n_sentences"] == 2


def test_summarize_ratio(client):
    doc = load_bundled_document()
    r = client.post(
        "/summarize",
        json={"text": doc, "ratio": 0.3},
    )
    assert r.status_code == 200
    assert r.json()["n_sentences"] >= 1


def test_summarize_rejects_empty_text(client):
    r = client.post("/summarize", json={"text": "", "n_sentences": 3})
    assert r.status_code == 422


def test_compare_returns_both(client):
    doc = load_bundled_document()
    r = client.post("/compare", json={"text": doc, "n_sentences": 2})
    assert r.status_code == 200
    payload = r.json()
    assert payload["textrank"]["method"] == "textrank"
    assert payload["tfidf_centroid"]["method"] == "tfidf_centroid"
    assert payload["textrank"]["n_sentences"] == 2
    assert payload["tfidf_centroid"]["n_sentences"] == 2


def test_summarize_score_is_float(client):
    doc = load_bundled_document()
    r = client.post("/summarize", json={"text": doc, "n_sentences": 1})
    payload = r.json()
    assert isinstance(payload["sentences"][0]["score"], float)
