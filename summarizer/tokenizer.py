"""Sentence-level tokenizer with abbreviation awareness.

Pure regex / Python — no nltk, no spaCy — so the package stays light.
Good enough for English news, blog posts, and documentation; it
won't handle every edge case of legal prose but it covers the common
ones: ``Mr.``, ``Inc.``, ``etc.``, decimal numbers, ellipses, and
quoted sentence endings.
"""

from __future__ import annotations

import re

_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "st",
    "jr",
    "sr",
    "prof",
    "inc",
    "ltd",
    "corp",
    "co",
    "etc",
    "eg",
    "ie",
    "vs",
    "no",
    "vol",
    "fig",
    "ed",
    "p",
    "pp",
    "u.s",
    "u.k",
    "a.m",
    "p.m",
}

_END_OF_SENTENCE = re.compile(
    r"""
    (?<=[\.\!\?])         # match after a sentence-ending punctuation
    [\"\)\]”]*        # optional closing quote / bracket
    \s+                    # one or more whitespace characters
    (?=                    # followed by:
        ['"\(\[“]?    # an optional opening quote / bracket
        [A-Z0-9]           # and an uppercase letter or digit
    )
    """,
    re.VERBOSE,
)


def _looks_like_abbreviation(text: str, index: int) -> bool:
    """Return True if the ``.`` at ``index`` follows a common abbreviation."""
    # Walk backwards to find the start of the token preceding the period.
    j = index - 1
    while j >= 0 and (text[j].isalpha() or text[j] == "."):
        j -= 1
    token = text[j + 1 : index].lower().strip(".")
    return token in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences.

    Conservative: collapses runs of whitespace inside each sentence and
    drops anything empty.
    """
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    for match in _END_OF_SENTENCE.finditer(text):
        end = match.start()
        # peek at the last non-space char before the boundary
        i = end - 1
        while i > start and text[i].isspace():
            i -= 1
        # if it's a period, double-check it's not part of an abbreviation
        if text[i] == "." and _looks_like_abbreviation(text, i):
            continue
        sentence = text[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences
