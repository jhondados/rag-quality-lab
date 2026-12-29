"""Answer a question with citations, or decline when the evidence is weak."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

from rag_quality.corpus import load_sections, load_yaml
from rag_quality.models import Generate, create_generator, ollama_embed
from rag_quality.retrieval import Hit, SearchIndex
from rag_quality.text import sentences, terms

DECLINED = "I did not find this in the documents you can read."
QUOTED = 3


@dataclass(frozen=True)
class Statement:
    text: str
    citations: list[int]


@dataclass(frozen=True)
class Answer:
    status: str
    """"answered" or "declined"."""
    reason: str
    statements: list[Statement]
    hits: list[Hit]
    evidence: float
    duration_ms: float

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.statements)

    @property
    def cited(self) -> list[Hit]:
        numbers = sorted({n for s in self.statements for n in s.citations})
        return [self.hits[n - 1] for n in numbers]


class Assistant:
    def __init__(self, index: SearchIndex, threshold: float, top_k: int = 3, generate: Generate | None = None):
        self.index = index
        self.threshold = threshold
        self.top_k = top_k
        self.generate = generate

    @classmethod
    def from_environment(cls) -> Assistant:
        """RAG_MODEL picks a language model and RAG_EMBEDDINGS an Ollama embedding model.

        Embeddings change the evidence scale, so run "rag-quality tune" and set RAG_THRESHOLD.
        """
        settings = load_yaml("settings.yaml")
        embeddings = os.environ.get("RAG_EMBEDDINGS")
        index = SearchIndex(load_sections(), ollama_embed(embeddings) if embeddings else None)
        return cls(
            index,
            float(os.environ.get("RAG_THRESHOLD", settings["evidence_threshold"])),
            settings["top_k"],
            create_generator(os.environ.get("RAG_MODEL")),
        )

    def ask(self, question: str, groups: frozenset[str], methods: list[str] | None = None) -> Answer:
        started = time.perf_counter()
        hits = self.index.search(question, groups, self.top_k, methods)
        evidence = max((self.index.section_evidence(question, h.section) for h in hits), default=0.0)

        def result(reason: str, statements: list[Statement] | None = None) -> Answer:
            duration = round((time.perf_counter() - started) * 1000, 2)
            return Answer(
                "answered" if statements else "declined", reason, statements or [], hits, round(evidence, 3), duration
            )

        if evidence < self.threshold:
            return result("The evidence is below the threshold.")
        if self.generate is None:
            return result("The sentences are quoted from the sources.", self._extract(question, hits))
        statements = parse_citations(self.generate(build_prompt(question, hits)), len(hits))
        if statements is None:
            return result("The model found no answer, or did not cite a valid source.")
        return result("A language model wrote the answer from the sources.", statements)

    def _extract(self, question: str, hits: list[Hit]) -> list[Statement]:
        """Quote the best sentence with its neighbors, up to three sentences of one section."""
        candidates = []
        for number, hit in enumerate(hits, start=1):
            title = set(terms(f"{hit.section.document} {hit.section.heading}"))
            parts = sentences(hit.section.text)
            for position, sentence in enumerate(parts):
                score = self.index.evidence(question, title | set(terms(sentence)))
                candidates.append((-score, number, position, parts))
        _, number, position, parts = min(candidates, key=lambda c: c[:3])
        start = max(0, min(position - 1, len(parts) - QUOTED))
        return [Statement(sentence, [number]) for sentence in parts[start : start + QUOTED]]


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(
        f"[{n}] {h.section.document}, {h.section.heading}\n{h.section.text}" for n, h in enumerate(hits, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def parse_citations(reply: str, source_count: int) -> list[Statement] | None:
    """Accept a reply only if every sentence cites a source that exists."""
    reply = " ".join(reply.split())
    if not reply or "NO ANSWER" in reply:
        return None
    reply = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", r" \2\1 ", reply)  # "Text. [1]" becomes "Text [1]."
    statements = []
    for sentence in sentences(reply.strip()):
        numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", sentence)})
        if not numbers or numbers[0] < 1 or numbers[-1] > source_count:
            return None
        text = re.sub(r"\s+([.!?])", r"\1", re.sub(r"\s*\[\d+\]", "", sentence)).strip()
        statements.append(Statement(text, numbers))
    return statements


def describe(answer: Answer) -> dict[str, Any]:
    """The answer as plain data for the API."""
    return {
        "status": answer.status,
        "reason": answer.reason,
        "text": answer.text or DECLINED,
        "statements": [{"text": s.text, "citations": s.citations} for s in answer.statements],
        "sources": [
            {
                "number": number,
                "id": hit.section.id,
                "document": hit.section.document,
                "heading": hit.section.heading,
                "text": hit.section.text,
                "ranks": hit.ranks,
                "cited": hit in answer.cited,
            }
            for number, hit in enumerate(answer.hits, start=1)
        ],
        "evidence": answer.evidence,
        "duration_ms": answer.duration_ms,
    }
