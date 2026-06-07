"""Tests for tokenizer, extractors, and CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from summarizer import (
    Summary,
    TextRankSummarizer,
    TfidfCentroidSummarizer,
    load_bundled_document,
    split_sentences,
)
from summarizer.cli import main as cli_main


def test_split_sentences_basic():
    s = split_sentences("Hello world. This is great! Is it? Yes.")
    assert s == ["Hello world.", "This is great!", "Is it?", "Yes."]


def test_split_sentences_handles_abbreviations():
    s = split_sentences("Mr. Smith went to the store. Then he came back.")
    assert len(s) == 2
    assert "Mr. Smith" in s[0]


def test_split_sentences_decimal_numbers():
    s = split_sentences("The price is 12.5 dollars. Tax is extra.")
    assert s == ["The price is 12.5 dollars.", "Tax is extra."]


def test_split_sentences_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_load_bundled_document_returns_text():
    doc = load_bundled_document()
    assert "James Webb" in doc
    assert len(doc) > 500


def test_textrank_extracts_n_sentences():
    doc = load_bundled_document()
    summary = TextRankSummarizer().summarize(doc, n_sentences=3)
    assert isinstance(summary, Summary)
    assert len(summary.sentences) == 3
    # original order is preserved
    assert summary.indices == sorted(summary.indices)


def test_textrank_returns_real_sentences_from_doc():
    doc = load_bundled_document()
    summary = TextRankSummarizer().summarize(doc, n_sentences=2)
    all_sentences = split_sentences(doc)
    for s in summary.sentences:
        assert s in all_sentences


def test_textrank_ratio_overrides_n_sentences():
    doc = load_bundled_document()
    n_total = len(split_sentences(doc))
    summary = TextRankSummarizer().summarize(doc, ratio=0.2)
    assert 1 <= len(summary.sentences) <= max(2, int(round(n_total * 0.2)) + 1)


def test_tfidf_centroid_extracts_n_sentences():
    doc = load_bundled_document()
    summary = TfidfCentroidSummarizer().summarize(doc, n_sentences=3)
    assert len(summary.sentences) == 3
    assert summary.indices == sorted(summary.indices)


def test_textrank_single_sentence_document():
    summary = TextRankSummarizer().summarize("hello world", n_sentences=3)
    assert summary.sentences == ["hello world"]
    assert summary.indices == [0]


def test_textrank_handles_empty_input():
    s1 = TextRankSummarizer().summarize("", n_sentences=3)
    s2 = TfidfCentroidSummarizer().summarize("", n_sentences=3)
    assert s1.sentences == []
    assert s2.sentences == []


def test_summary_text_concatenates():
    s = Summary(sentences=["a.", "b."], indices=[0, 2], scores=[0.5, 0.3])
    assert s.text == "a. b."


def test_textrank_scores_are_positive_and_finite():
    doc = load_bundled_document()
    summary = TextRankSummarizer().summarize(doc, n_sentences=3)
    for score in summary.scores:
        assert np.isfinite(score)
        assert score > 0


def test_cli_demo_textrank(capsys):
    rc = cli_main(["summarize", "--demo", "--method", "textrank", "--n", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.strip()
    # output prefixed with [N] format
    assert out.strip().startswith("[")


def test_cli_demo_json(capsys):
    rc = cli_main(["summarize", "--demo", "--n", "2", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["method"] == "textrank"
    assert payload["n_sentences"] == 2
    assert "James Webb" in payload["text"] or len(payload["text"]) > 0


def test_cli_compare_shows_both(capsys):
    rc = cli_main(["compare", "--demo", "--n", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "textrank" in out
    assert "tfidf_centroid" in out
