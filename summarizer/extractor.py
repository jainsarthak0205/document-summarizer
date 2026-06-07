"""TextRank and TF-IDF-centroid extractive summarizers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .tokenizer import split_sentences


@dataclass
class Summary:
    sentences: list[str]
    indices: list[int]  # positions in the original document
    scores: list[float]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def _pagerank(matrix: np.ndarray, *, damping: float = 0.85, n_iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Power-iteration PageRank on a non-negative similarity matrix."""
    n = matrix.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)
    # Normalize rows so each row sums to 1 (zero-row safe)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transition = matrix / row_sums
    scores = np.full(n, 1.0 / n, dtype=float)
    for _ in range(n_iters):
        new_scores = (1.0 - damping) / n + damping * (transition.T @ scores)
        if np.linalg.norm(new_scores - scores, ord=1) < tol:
            scores = new_scores
            break
        scores = new_scores
    return scores


def _position_weight(n_sentences: int, *, alpha: float = 0.2) -> np.ndarray:
    """A small lead-bias: earlier sentences get a tiny boost."""
    if n_sentences == 0:
        return np.zeros(0, dtype=float)
    positions = np.arange(n_sentences)
    return 1.0 + alpha * (1.0 - positions / max(n_sentences - 1, 1))


class TextRankSummarizer:
    """Extractive summarization via TextRank on a sentence-similarity graph.

    Each sentence is a node; edges weight is TF-IDF cosine similarity.
    Run PageRank on the graph; the top-scoring sentences (with a small
    lead-bias) form the summary, in original-document order.
    """

    def __init__(
        self,
        *,
        min_df: int = 1,
        max_features: int | None = 5_000,
        damping: float = 0.85,
        position_alpha: float = 0.2,
    ) -> None:
        self.min_df = min_df
        self.max_features = max_features
        self.damping = damping
        self.position_alpha = position_alpha

    def _score(self, sentences: list[str]) -> np.ndarray:
        if not sentences:
            return np.zeros(0, dtype=float)
        if len(sentences) == 1:
            return np.array([1.0])
        vectorizer = TfidfVectorizer(
            lowercase=True,
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=True,
        )
        try:
            matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            # Fallback when min_df rejects everything (e.g., very short doc)
            vectorizer = TfidfVectorizer(lowercase=True)
            matrix = vectorizer.fit_transform(sentences)
        sims = cosine_similarity(matrix)
        np.fill_diagonal(sims, 0.0)
        pr = _pagerank(sims, damping=self.damping)
        weights = _position_weight(len(sentences), alpha=self.position_alpha)
        return pr * weights

    def summarize(
        self,
        text: str,
        *,
        n_sentences: int = 3,
        ratio: float | None = None,
    ) -> Summary:
        sentences = split_sentences(text)
        if not sentences:
            return Summary(sentences=[], indices=[], scores=[])
        if ratio is not None:
            n_sentences = max(1, int(round(len(sentences) * ratio)))
        n_sentences = max(1, min(n_sentences, len(sentences)))
        scores = self._score(sentences)
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:n_sentences]
        ranked.sort(key=lambda x: x[0])  # restore document order
        picked = [(i, sentences[i], float(scores[i])) for i, _ in ranked]
        return Summary(
            sentences=[s for _, s, _ in picked],
            indices=[i for i, _, _ in picked],
            scores=[sc for _, _, sc in picked],
        )


class TfidfCentroidSummarizer:
    """Strong baseline: rank sentences by cosine similarity to the document centroid."""

    def __init__(self, *, min_df: int = 1, max_features: int | None = 5_000) -> None:
        self.min_df = min_df
        self.max_features = max_features

    def _score(self, sentences: list[str]) -> np.ndarray:
        if not sentences:
            return np.zeros(0, dtype=float)
        vectorizer = TfidfVectorizer(
            lowercase=True,
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=True,
        )
        try:
            matrix = vectorizer.fit_transform(sentences).toarray()
        except ValueError:
            vectorizer = TfidfVectorizer(lowercase=True)
            matrix = vectorizer.fit_transform(sentences).toarray()
        # L2 normalize so cosine = dot
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms
        centroid = matrix.mean(axis=0, keepdims=True)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        return (matrix @ centroid.T).ravel()

    def summarize(
        self,
        text: str,
        *,
        n_sentences: int = 3,
        ratio: float | None = None,
    ) -> Summary:
        sentences = split_sentences(text)
        if not sentences:
            return Summary(sentences=[], indices=[], scores=[])
        if ratio is not None:
            n_sentences = max(1, int(round(len(sentences) * ratio)))
        n_sentences = max(1, min(n_sentences, len(sentences)))
        scores = self._score(sentences)
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:n_sentences]
        ranked.sort(key=lambda x: x[0])
        picked = [(i, sentences[i], float(scores[i])) for i, _ in ranked]
        return Summary(
            sentences=[s for _, s, _ in picked],
            indices=[i for i, _, _ in picked],
            scores=[sc for _, _, sc in picked],
        )
