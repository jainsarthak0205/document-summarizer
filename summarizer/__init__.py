"""summarizer — extractive document summarization with TextRank and TF-IDF baselines."""

from .tokenizer import split_sentences
from .extractor import TextRankSummarizer, TfidfCentroidSummarizer, Summary
from .dataset import load_bundled_document

__all__ = [
    "split_sentences",
    "TextRankSummarizer",
    "TfidfCentroidSummarizer",
    "Summary",
    "load_bundled_document",
]
__version__ = "0.1.0"
