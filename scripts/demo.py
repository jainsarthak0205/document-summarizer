"""Run both summarizers on the bundled article."""

from __future__ import annotations

from summarizer import TextRankSummarizer, TfidfCentroidSummarizer, load_bundled_document


def main() -> None:
    doc = load_bundled_document()
    for label, summarizer in (
        ("TextRank", TextRankSummarizer()),
        ("TF-IDF centroid", TfidfCentroidSummarizer()),
    ):
        s = summarizer.summarize(doc, n_sentences=3)
        print(f"=== {label} ===")
        for i, sentence in zip(s.indices, s.sentences):
            print(f"  [{i}] {sentence}")
        print()


if __name__ == "__main__":
    main()
