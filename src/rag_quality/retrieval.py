"""Search sections with BM25, character trigrams and optional embeddings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from rag_quality.corpus import Section
from rag_quality.text import similarity, terms, trigrams

Embed = Callable[[list[str]], np.ndarray]
RRF_K = 60
K1, B = 1.5, 0.75


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    """The position that each search method gave to this section."""


class _Sparse:
    """A weighted term matrix. Rows are sections."""

    def __init__(self, counts: Sequence[Counter[str]]):
        vocabulary = sorted(set().union(*counts))
        self.columns = {term: i for i, term in enumerate(vocabulary)}
        self.counts = np.zeros((len(counts), len(vocabulary)))
        for row, counter in enumerate(counts):
            for term, count in counter.items():
                self.counts[row, self.columns[term]] = count
        frequency = (self.counts > 0).sum(axis=0)
        self.idf = np.log(1 + (len(counts) - frequency + 0.5) / (frequency + 0.5))


class SearchIndex:
    def __init__(self, sections: Sequence[Section], embed: Embed | None = None):
        if not sections:
            raise ValueError("The index needs at least one section.")
        self.sections = list(sections)
        texts = [s.search_text for s in self.sections]

        self._bm25 = {stemming: self._build_bm25(texts, stemming) for stemming in (True, False)}
        self._grams = _Sparse([trigrams(t) for t in texts])
        weights = np.log1p(self._grams.counts) * self._grams.idf
        self._gram_weights = weights / np.linalg.norm(weights, axis=1, keepdims=True)

        self._embed = embed
        self._latest_vector: tuple[str, np.ndarray] | None = None
        self._vectors = self._unit(embed(texts)) if embed else None
        self._section_terms = [set(terms(t)) for t in texts]
        words = self._bm25[True][0]
        self._idf = {term: float(words.idf[i]) for term, i in words.columns.items()}
        self._latest: tuple[str, list[tuple[str, float]]] = ("", [])
        self._unknown_idf = float(np.log(1 + (len(texts) + 0.5) / 0.5))

    @property
    def methods(self) -> list[str]:
        return ["bm25", "trigrams"] + (["embeddings"] if self._embed else [])

    def search(
        self, question: str, groups: frozenset[str], k: int = 5, methods: Sequence[str] | None = None
    ) -> list[Hit]:
        """Return the best sections among those that the groups may read.

        The permission filter runs before ranking. A hidden section cannot take a place in the results.
        """
        allowed = np.array([i for i, s in enumerate(self.sections) if s.groups & groups], dtype=int)
        if not allowed.size:
            return []
        fused: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        for method in methods or self.methods:
            scores = self._scores(method, question)
            order = allowed[np.argsort(-scores[allowed], kind="stable")]
            for rank, row in enumerate((int(r) for r in order if scores[r] > 0), start=1):
                fused[row] = fused.get(row, 0.0) + 1 / (RRF_K + rank)
                ranks.setdefault(row, {})[method] = rank
        best = sorted(fused, key=lambda row: (-fused[row], row))[:k]
        return [Hit(self.sections[row], fused[row], ranks[row]) for row in best]

    def evidence(self, question: str, text_terms: set[str]) -> float:
        """The share of the question that the text covers, from 0 to 1. Rare words weigh more."""
        total = covered = 0.0
        for term, weight in self._question_weights(question):
            total += weight
            covered += weight * max((similarity(term, t) for t in text_terms), default=0.0)
        return covered / total if total else 0.0

    def _question_weights(self, question: str) -> list[tuple[str, float]]:
        """Cached for the latest question, because one answer scores many sentences."""
        latest = self._latest  # a local copy, because API requests share this object
        if latest[0] != question:
            latest = (question, [(term, self._weight(term)) for term in sorted(set(terms(question)))])
            self._latest = latest
        return latest[1]

    def _weight(self, term: str) -> float:
        """The rarity of a term. A typo gets the weight of the closest known term."""
        if term in self._idf:
            return self._idf[term]
        known = max(self._idf, key=lambda t: similarity(term, t))
        return self._idf[known] if similarity(term, known) else self._unknown_idf

    def section_evidence(self, question: str, section: Section) -> float:
        """Word coverage. With embeddings, the cosine similarity counts if it is higher."""
        row = self.sections.index(section)
        covered = self.evidence(question, self._section_terms[row])
        return max(covered, float(self._scores("embeddings", question)[row])) if self._embed else covered

    def _scores(self, method: str, question: str) -> np.ndarray:
        if method == "bm25":
            return self._bm25_scores(terms(question), True)
        if method == "bm25 without stemming":
            return self._bm25_scores(terms(question, stemming=False), False)
        if method == "trigrams":
            query = np.zeros(len(self._grams.columns))
            for gram, count in trigrams(question).items():
                if gram in self._grams.columns:
                    column = self._grams.columns[gram]
                    query[column] = np.log1p(count) * self._grams.idf[column]
            norm = np.linalg.norm(query)
            return self._gram_weights @ query / norm if norm else np.zeros(len(self.sections))
        if method == "embeddings" and self._embed and self._vectors is not None:
            latest = self._latest_vector
            if latest is None or latest[0] != question:
                latest = (question, self._unit(self._embed([question]))[0])
                self._latest_vector = latest
            return self._vectors @ latest[1]
        raise ValueError(f"Unknown search method: {method}")

    @staticmethod
    def _build_bm25(texts: list[str], stemming: bool) -> tuple[_Sparse, np.ndarray]:
        index = _Sparse([Counter(terms(t, stemming)) for t in texts])
        lengths = index.counts.sum(axis=1, keepdims=True)
        saturation = index.counts + K1 * (1 - B + B * lengths / lengths.mean())
        return index, index.idf * index.counts * (K1 + 1) / saturation

    def _bm25_scores(self, query: list[str], stemming: bool) -> np.ndarray:
        index, weights = self._bm25[stemming]
        columns = [index.columns[t] for t in set(query) if t in index.columns]
        return weights[:, columns].sum(axis=1)

    @staticmethod
    def _unit(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=float)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
