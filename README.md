# RAG Quality Lab

RAG Quality Lab answers questions about company documents, cites its sources and says when it does not know. A second screen shows how good those answers are, measured on labeled questions.

![Quality screen](docs/quality.png)

> **Status:** the results here use lexical search and sentences quoted from the documents, with no language model. The Ollama and Gemini adapters are tested with simulated responses only. The company, its documents and the questions are fictional.

## What it does

- **Searches in two ways.** BM25 matches words and character trigrams tolerate typos. Reciprocal rank fusion joins both lists.
- **Applies permissions before ranking.** An engineer and an employee can ask the same question and get different results. The reply for a hidden document is the same as for a missing one.
- **Declines when the evidence is weak.** It then shows the closest sections that the person may read.
- **Cites every sentence.** If a language model writes the answer, a sentence without a valid citation rejects the whole answer.
- **Measures itself.** The quality screen compares search methods, shows results by question type and lists every question with its outcome.

![Chat screen](docs/ask.jpg)

## Quick start

You need Python 3.12 or later. It runs without an API key or a model.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

rag-quality serve              # http://127.0.0.1:8000
rag-quality ask "How much does on-call duty pay per week?" --role engineer
rag-quality eval
```

`python -m rag_quality.cli` works in place of the `rag-quality` command.

With Docker:

```bash
docker build -t rag-quality-lab .
docker run -p 8000:8000 rag-quality-lab
```

## Results

43 test questions, measured on December 29, 2026.

| Question type | Success |
|---|---:|
| Direct | 12 of 12 |
| Paraphrase | 0 of 11 |
| With typos | 4 of 6 |
| No permission, must decline | 6 of 6 |
| Not covered, must decline | 7 of 8 |

The assistant answered 55% of the 29 answerable questions correctly (95% interval 38% to 72%). It declined 93% of the 14 others correctly (79% to 100%). No role received a section it may not read, in 3,150 search results.

**The main finding is the paraphrase row.** Lexical search needs shared words. "Can I put client information into ChatGPT?" and "Never paste customer data into a public AI tool" have the same meaning and almost no words in common. The assistant declined all 11 of these questions, so it gave no wrong answer, but it also did not help. Embeddings are the usual remedy, and the code accepts them. They are not measured yet.

| Search method, 29 answerable questions | Right section first | Right section in top 3 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| BM25 without stemming | 52% | 62% | 0.56 | 0.58 |
| BM25 | 59% | 66% | 0.62 | 0.63 |
| Character trigrams | 69% | 69% | 0.71 | 0.73 |
| Hybrid, in use | 62% | 72% | 0.68 | 0.71 |

Trigrams alone put the right section first more often than the hybrid. With 29 questions the intervals overlap, so this does not show which one is better. The hybrid was chosen before the test questions were run, so it stays.

## How the evaluation stays fair

- 20 development questions set the evidence threshold. The 43 test questions are only for reporting. A test checks that the saved threshold is the one that `rag-quality tune` finds.
- An answer is correct only if it cites the labeled section and contains the expected facts.
- The questions and the documents have the same author. Real questions from users would be harder.

## Use a language model or embeddings

```bash
export RAG_MODEL=ollama:<model>          # or gemini:<model>, which uses your Google Cloud account
export RAG_EMBEDDINGS=<Ollama embedding model>
rag-quality tune                         # embeddings change the evidence scale
export RAG_THRESHOLD=<best threshold>
rag-quality eval
```

For Gemini, also set `GOOGLE_CLOUD_PROJECT` and log in with `gcloud auth application-default login`. The quality screen always measures quoted answers. Use `rag-quality eval` to measure a language model.

## Code

| Path | Content |
|---|---|
| `src/rag_quality/data/` | Documents, labeled questions and settings |
| `src/rag_quality/retrieval.py` | Search, rank fusion, permission filter and evidence score |
| `src/rag_quality/assistant.py` | Answers, citations and the decision to decline |
| `src/rag_quality/evaluation.py` | Metrics, threshold choice and permission check |
| `src/rag_quality/models.py` | Ollama and Gemini |
| `src/rag_quality/api.py`, `web/` | API and screens |

## Tests

```bash
pytest
ruff check .
```

CI also runs `rag-quality eval` and fails if quality drops below a floor or if a role receives a hidden section.

## Known limits

- The person picks a role on the page, because this is a demo. A real system must take the role from a verified login.
- 20 short documents in English are a small corpus. The index stays in memory.
- The evidence score counts shared words. It can accept a question that uses the same words with another meaning. "How many people work here?" was answered by mistake for this reason.
- Each question stands alone. The assistant does not remember the conversation.

## License

[MIT](LICENSE)
