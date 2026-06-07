"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import load_bundled_document
from .extractor import TextRankSummarizer, TfidfCentroidSummarizer


def _read_input(args: argparse.Namespace) -> str:
    if args.path:
        return Path(args.path).read_text(encoding="utf-8")
    if args.demo:
        return load_bundled_document()
    data = sys.stdin.read()
    return data


def _summarize(text: str, args: argparse.Namespace):
    if args.method == "textrank":
        s = TextRankSummarizer()
    else:
        s = TfidfCentroidSummarizer()
    if args.ratio is not None:
        return s.summarize(text, ratio=args.ratio)
    return s.summarize(text, n_sentences=args.n)


def _cmd_summarize(args: argparse.Namespace) -> int:
    text = _read_input(args)
    if not text.strip():
        print("no input text (use --demo, --path, or pipe via stdin)", file=sys.stderr)
        return 2
    summary = _summarize(text, args)
    if args.json:
        print(
            json.dumps(
                {
                    "method": args.method,
                    "n_sentences": len(summary.sentences),
                    "indices": summary.indices,
                    "scores": [round(s, 4) for s in summary.scores],
                    "text": summary.text,
                }
            )
        )
    else:
        for i, sentence in zip(summary.indices, summary.sentences):
            print(f"[{i}] {sentence}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    text = _read_input(args)
    if not text.strip():
        print("no input text (use --demo, --path, or pipe via stdin)", file=sys.stderr)
        return 2
    for method in ("textrank", "tfidf_centroid"):
        args.method = method
        summary = _summarize(text, args)
        print(f"\n=== {method} ===")
        for i, sentence in zip(summary.indices, summary.sentences):
            print(f"  [{i}] {sentence}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="summarizer",
        description="Extractive document summarization with TextRank and a TF-IDF centroid baseline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_s = sub.add_parser("summarize", help="summarize text from a file, stdin, or the bundled demo")
    src = p_s.add_mutually_exclusive_group()
    src.add_argument("--path", help="path to a text file to summarize")
    src.add_argument("--demo", action="store_true", help="use the bundled sample article")
    p_s.add_argument("--method", choices=("textrank", "tfidf_centroid"), default="textrank")
    p_s.add_argument("--n", type=int, default=3, help="how many sentences to keep")
    p_s.add_argument("--ratio", type=float, default=None, help="if given, keep this fraction of sentences")
    p_s.add_argument("--json", action="store_true")
    p_s.set_defaults(func=_cmd_summarize)

    p_c = sub.add_parser("compare", help="show both methods side-by-side")
    src2 = p_c.add_mutually_exclusive_group()
    src2.add_argument("--path", help="path to a text file")
    src2.add_argument("--demo", action="store_true")
    p_c.add_argument("--n", type=int, default=3)
    p_c.add_argument("--ratio", type=float, default=None)
    p_c.add_argument("--json", action="store_true")
    p_c.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
