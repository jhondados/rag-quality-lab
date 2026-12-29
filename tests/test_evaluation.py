import pytest

from rag_quality.assistant import Assistant
from rag_quality.corpus import load_sections, load_yaml
from rag_quality.evaluation import (
    evaluate,
    interval,
    judge,
    load_questions,
    permission_check,
    rank_metrics,
    role_groups,
    tune,
)


def test_labels_are_valid():
    sections = {s.id: s for s in load_sections()}
    questions = load_questions()
    assert len({q.id for q in questions}) == len(questions)
    assert len({q.question for q in questions}) == len(questions)
    for q in questions:
        assert q.answerable == (q.type not in ("no permission", "not covered"))
        assert q.answerable == bool(q.facts)
        for section_id in q.sections:
            assert sections[section_id].groups & role_groups(q.role)
            assert all(fact.lower() in sections[section_id].text.lower() for fact in q.facts), q.id


def test_rank_metrics_known_values():
    assert rank_metrics(["a", "b"], ["a"]) == {"hit_1": 1, "hit_3": 1, "mrr": 1, "ndcg_5": 1}
    second = rank_metrics(["x", "a"], ["a"])
    assert (second["hit_1"], second["hit_3"], second["mrr"]) == (0, 1, 0.5)
    assert second["ndcg_5"] == pytest.approx(0.6309, abs=1e-4)
    assert set(rank_metrics([], ["a"]).values()) == {0}


def test_interval():
    low, high = interval([1.0] * 8 + [0.0] * 2)
    assert low < 0.8 < high
    assert interval([1.0, 1.0]) == (1.0, 1.0)


def test_judge(assistant):
    questions = {q.id: q for q in load_questions()}

    def outcome(question, ask_as, threshold):
        answer = Assistant(assistant.index, threshold).ask(ask_as, role_groups("employee"))
        return judge(questions[question], answer)

    assert outcome("t05", "learning budget", 0.5) == "correct"
    assert outcome("t05", "gym", 0.5) == "wrong answer"
    assert outcome("t05", "learning budget", 1.1) == "wrongly declined"
    assert outcome("t38", "capital of Australia", 0.5) == "correctly declined"
    assert outcome("t38", "gym", 0.5) == "should have declined"


def test_saved_threshold_is_the_tuned_threshold(assistant):
    assert tune(assistant)[0] == load_yaml("settings.yaml")["evidence_threshold"]


def test_no_role_ever_receives_a_hidden_section(index):
    result = permission_check(index)
    assert result["results_checked"] > 1000
    assert result["leaked"] == 0


def test_report(assistant):
    report = evaluate(assistant)
    assert len(report["questions"]) == report["answers"]["count"] + report["declines"]["count"] == 43
    assert [row["name"] for row in report["retrieval"] if row["active"]] == ["Hybrid, BM25 and trigrams"]
    # Quality floor for CI. It sits below the measured values, so it catches a regression and not noise.
    assert report["answers"]["rate"] >= 0.5
    assert report["declines"]["rate"] >= 0.85
