# document-summarizer

> **Extractive summarization, transparent and offline.**
> Two algorithms, one sentence tokenizer, zero LLMs.

Pick the most representative sentences from a document. Two
implementations to choose between:

| Method            | Idea                                                                   |
| ----------------- | ---------------------------------------------------------------------- |
| `textrank`        | PageRank over a sentence-similarity graph (TF-IDF cosine edge weights) |
| `tfidf_centroid`  | Rank each sentence by similarity to the document's average vector      |

The sentence tokenizer handles common English abbreviations
(`Mr.`, `Inc.`, `vs.`, `etc.`), decimal numbers, and quoted endings
without needing nltk or spaCy.

## Install

```bash
pip install -r requirements.txt        # numpy + sklearn + fastapi + uvicorn
pip install -r requirements-dev.txt    # + pytest + httpx
```

## CLI

Summarize the bundled article (~5 paragraphs about the James Webb Space
Telescope) with the default 3-sentence TextRank summary:

```bash
python -m summarizer summarize --demo
# [0] The James Webb Space Telescope, the largest and most powerful space telescope ever built, was launched on Christmas Day 2021 from French Guiana.
# [8] It has characterized the atmospheres of exoplanets, detecting molecules such as water vapor, carbon dioxide, and methane in the atmospheres of worlds many tens of light years away.
# [12] The Webb mission has rapidly become the centerpiece of contemporary astronomy and is reshaping our understanding of how the universe evolves.
```

Pipe text from stdin, use the TF-IDF centroid baseline, JSON output:

```bash
cat article.txt | python -m summarizer summarize --method tfidf_centroid --n 5 --json
```

Compare both methods on the same text:

```bash
python -m summarizer compare --demo --n 3
```

Keep a fixed fraction instead of a count:

```bash
python -m summarizer summarize --demo --ratio 0.2     # ≈20% of sentences
```

## Python API

```python
from summarizer import TextRankSummarizer, TfidfCentroidSummarizer, load_bundled_document

doc = load_bundled_document()
summary = TextRankSummarizer().summarize(doc, n_sentences=3)
print(summary.text)
for idx, sentence, score in zip(summary.indices, summary.sentences, summary.scores):
    print(f"[{idx}] ({score:.3f}) {sentence}")
```

## HTTP API

```bash
uvicorn summarizer.api:app --host 0.0.0.0 --port 8000
```

| Endpoint        | Method | What it does                                         |
| --------------- | ------ | ---------------------------------------------------- |
| `/health`       | GET    | Liveness probe                                       |
| `/info`         | GET    | Available methods, bundled-doc sentence count        |
| `/summarize`    | POST   | Summarize an arbitrary text                          |
| `/compare`      | POST   | Run both methods side by side                        |

```bash
curl -s -X POST http://localhost:8000/summarize \
  -H 'content-type: application/json' \
  -d '{
    "text": "The Apollo program ran from 1961 to 1972. ...",
    "method": "textrank",
    "n_sentences": 3
  }' | jq

curl -s -X POST http://localhost:8000/compare \
  -H 'content-type: application/json' \
  -d '{"text": "...long article...", "ratio": 0.25}' | jq
```

## Deploy

```bash
docker build -t document-summarizer .
docker run --rm -p 8000:8000 document-summarizer

curl http://localhost:8000/health
curl -X POST http://localhost:8000/summarize \
  -H 'content-type: application/json' \
  -d '{"text": "Short text. Then more. And the third sentence.", "n_sentences": 2}'
```

The container has no model downloads to wait for — TF-IDF + PageRank
are pure NumPy. Cold-start is sub-second. Drop it into Hugging Face
Spaces (SDK = Docker), Render, Railway, Fly, Cloud Run, or any
Kubernetes ingress.

## How TextRank works

1. **Split** the document into sentences with `tokenizer.split_sentences`.
2. **Embed** each sentence as a TF-IDF vector.
3. **Build a graph** whose edge weights are pairwise cosine similarity
   (self-loops zeroed).
4. **Run PageRank** on the graph (power iteration, damping = 0.85).
5. **Weight** the PageRank scores by a small lead-bias factor (earlier
   sentences score very slightly higher — practical for news prose).
6. **Pick the top-k**, then re-sort by original position so the summary
   reads in narrative order.

The whole algorithm lives in ~50 readable lines in
[`extractor.py`](summarizer/extractor.py).

## Tests

```bash
pytest
```

24 tests in two suites:

- **Library (16)** — sentence tokenizer (abbreviations, decimals,
  empty, common cases), bundled document, TextRank shape and contents,
  ratio handling, single-sentence edge case, empty-input handling,
  Summary.text concatenation, scores positive and finite, both CLI
  flows (summarize text + JSON, compare).
- **HTTP API (8)** — /health, /info, /summarize with each method, ratio
  mode, empty text rejection, /compare returns both methods, scores are
  floats.

## License

MIT — see [LICENSE](LICENSE).
