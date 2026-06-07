"""FastAPI service for the extractive summarizer.

Endpoints:
- ``GET  /health``      — liveness probe
- ``GET  /info``        — available methods and sentence count of the bundled doc
- ``POST /summarize``   — summarize an arbitrary text
- ``POST /compare``     — run both methods on the same text

Run::

    uvicorn summarizer.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dataset import load_bundled_document
from .extractor import TextRankSummarizer, TfidfCentroidSummarizer
from .tokenizer import split_sentences

app = FastAPI(
    title="document-summarizer",
    version="0.1.0",
    description="Extractive document summarization with TextRank and a TF-IDF centroid baseline.",
)


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="the document text to summarize")
    method: Literal["textrank", "tfidf_centroid"] = "textrank"
    n_sentences: int = Field(default=3, ge=1, le=50)
    ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SummarySentence(BaseModel):
    index: int
    text: str
    score: float


class SummaryResponse(BaseModel):
    method: str
    n_sentences: int
    sentences: list[SummarySentence]
    text: str


class CompareResponse(BaseModel):
    textrank: SummaryResponse
    tfidf_centroid: SummaryResponse


def _build(method: str):
    if method == "textrank":
        return TextRankSummarizer()
    if method == "tfidf_centroid":
        return TfidfCentroidSummarizer()
    raise HTTPException(status_code=400, detail=f"unknown method: {method}")


def _run(text: str, method: str, n_sentences: int, ratio: Optional[float]) -> SummaryResponse:
    summarizer = _build(method)
    if ratio is not None:
        summary = summarizer.summarize(text, ratio=ratio)
    else:
        summary = summarizer.summarize(text, n_sentences=n_sentences)
    return SummaryResponse(
        method=method,
        n_sentences=len(summary.sentences),
        sentences=[
            SummarySentence(index=i, text=s, score=sc)
            for i, s, sc in zip(summary.indices, summary.sentences, summary.scores)
        ],
        text=summary.text,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, object]:
    doc = load_bundled_document()
    return {
        "methods": ["textrank", "tfidf_centroid"],
        "bundled_sentence_count": len(split_sentences(doc)),
    }


@app.post("/summarize", response_model=SummaryResponse)
def summarize(body: SummarizeRequest) -> SummaryResponse:
    return _run(body.text, body.method, body.n_sentences, body.ratio)


@app.post("/compare", response_model=CompareResponse)
def compare(body: SummarizeRequest) -> CompareResponse:
    return CompareResponse(
        textrank=_run(body.text, "textrank", body.n_sentences, body.ratio),
        tfidf_centroid=_run(body.text, "tfidf_centroid", body.n_sentences, body.ratio),
    )
