"""Measure retrieval, answers, declined questions and permissions."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from rag_quality.assistant import Answer, Assistant
from rag_quality.corpus import load_yaml
from rag_quality.retrieval import SearchIndex

ABLATION = {
    "BM25 without stemming": ["bm25 without stemming"],
    "BM25": ["bm25"],
    "Character trigrams": ["trigrams"],
    "Hybrid, BM25 and trigrams": ["bm25", "trigrams"],
}


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    split: Literal["dev", "test"]
    type: Literal["direct", "paraphrase", "typo", "no permission", "not covered"]
    role: str
    question: str
    sections: list[str] = []
    facts: list[str] = []

    @property
    def answerable(self) -> bool:
        return bool(self.sections)


def load_questions(split: str | None = None) -> list[Question]:
    questions = [Question(**q) for q in load_yaml("questions.yaml")["questions"]]
    return [q for q in questions if split in (None, q.split)]


def role_groups(role: str) -> frozenset[str]:
    return frozenset(load_yaml("settings.yaml")["roles"][role])


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def interval(values: Sequence[float], resamples: int = 2000) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean over questions."""
    rng = random.Random(0)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def rank_metrics(found: list[str], relevant: list[str], k: int = 5) -> dict[str, float]:
    hits = [section in relevant for section in found[:k]]
    first = hits.index(True) + 1 if True in hits else None
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return {
        "hit_1": float(first == 1),
        "hit_3": float(first is not None and first <= 3),
        "mrr": 1 / first if first else 0.0,
        "ndcg_5": sum(1 / math.log2(i + 2) for i, hit in enumerate(hits) if hit) / ideal,
    }


def judge(question: Question, answer: Answer) -> str:
    """Name the outcome of one question."""
    if not question.answerable:
        return "correctly declined" if answer.status == "declined" else "should have declined"
    if answer.status == "declined":
        return "wrongly declined"
    cites_label = any(hit.section.id in question.sections for hit in answer.cited)
    has_facts = all(fact.lower() in answer.text.lower() for fact in question.facts)
    return "correct" if cites_label and has_facts else "wrong answer"


SUCCESS = ("correct", "correctly declined")


def sweep(assistant: Assistant, questions: list[Question]) -> list[dict[str, float]]:
    """Results at each evidence threshold."""
    judged = []
    for q in questions:
        always = Assistant(assistant.index, 0.0, assistant.top_k, assistant.generate).ask(
            q.question, role_groups(q.role)
        )
        judged.append((q, always.evidence, judge(q, always) == "correct"))
    answerable = [j for j in judged if j[0].answerable]
    unanswerable = [j for j in judged if not j[0].answerable]
    rows = []
    for step in range(21):
        threshold = step / 20
        rows.append(
            {
                "threshold": threshold,
                "correct_answers": mean([e >= threshold and ok for _, e, ok in answerable]),
                "correct_declines": mean([e < threshold for _, e, _ in unanswerable]),
            }
        )
    return rows


def tune(assistant: Assistant) -> tuple[float, list[dict[str, float]]]:
    """Pick the threshold with the best mean of both rates on the dev split. Ties go to the middle."""
    rows = sweep(assistant, load_questions("dev"))
    scores = [row["correct_answers"] + row["correct_declines"] for row in rows]
    best = [row["threshold"] for row, score in zip(rows, scores, strict=True) if score >= max(scores) - 1e-9]
    return best[len(best) // 2], rows


def permission_check(index: SearchIndex) -> dict[str, int]:
    """Ask every question as every role and count sections that the role may not read."""
    checked = leaked = 0
    for role in load_yaml("settings.yaml")["roles"]:
        groups = role_groups(role)
        for q in load_questions():
            for hit in index.search(q.question, groups, k=10):
                checked += 1
                leaked += not (hit.section.groups & groups)
    return {"results_checked": checked, "leaked": leaked}


def evaluate(assistant: Assistant, split: str = "test") -> dict[str, Any]:
    questions = load_questions(split)
    answerable = [q for q in questions if q.answerable]
    configurations = dict(ABLATION)
    if "embeddings" in assistant.index.methods:
        configurations["Hybrid with embeddings"] = assistant.index.methods

    retrieval = []
    for name, methods in configurations.items():
        rows = []
        for q in answerable:
            hits = assistant.index.search(q.question, role_groups(q.role), 5, methods)
            rows.append(rank_metrics([h.section.id for h in hits], q.sections))
        retrieval.append(
            {
                "name": name,
                "active": methods == assistant.index.methods,
                "hit_3_interval": interval([r["hit_3"] for r in rows]),
                **{metric: mean([r[metric] for r in rows]) for metric in rows[0]},
            }
        )

    results = []
    for q in questions:
        answer = assistant.ask(q.question, role_groups(q.role))
        outcome = judge(q, answer)
        results.append(
            {
                **q.model_dump(),
                "outcome": outcome,
                "success": outcome in SUCCESS,
                "evidence": answer.evidence,
                "answer": answer.text,
                "found": [h.section.id for h in answer.hits],
            }
        )

    def rate(rows: list[dict[str, Any]], key: str = "success") -> dict[str, Any]:
        values = [float(r[key]) for r in rows]
        return {"rate": mean(values), "interval": interval(values), "count": len(values)}

    types: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        types.setdefault(r["type"], []).append(r)
    given = [r for r in results if r["outcome"] in ("correct", "wrong answer", "should have declined")]
    return {
        "split": split,
        "model": "a language model" if assistant.generate else "quoted sentences and no language model",
        "threshold": assistant.threshold,
        "answers": rate([r for r in results if r["sections"]]),
        "declines": rate([r for r in results if not r["sections"]]),
        "precision": rate(given) if given else None,
        "permissions": permission_check(assistant.index),
        "retrieval": retrieval,
        "types": [{"type": name, **rate(rows)} for name, rows in types.items()],
        "sweep": sweep(assistant, load_questions("dev")),
        "questions": results,
    }
