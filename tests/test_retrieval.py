import numpy as np
import pytest

from rag_quality.corpus import Section
from rag_quality.retrieval import SearchIndex

ALL = frozenset({"all"})


def section(name, text, *groups):
    return Section(name, name, "Doc", name, text, frozenset(groups or ["all"]))


def test_best_match_comes_first(index):
    assert index.search("How much is the learning budget?", ALL)[0].section.id == "benefits#learning-budget"


def test_trigrams_find_typos_that_bm25_misses(index):
    assert index.search("resrve meetng", ALL, methods=["bm25"]) == []
    assert index.search("resrve meetng", ALL, methods=["trigrams"])[0].section.id == "office#meeting-rooms"


def test_hidden_sections_do_not_take_a_place():
    sections = [section(f"secret{i}", "bonus bonus bonus", "hr") for i in range(5)] + [section("open", "bonus news")]
    index = SearchIndex(sections)
    assert [h.section.id for h in index.search("bonus", ALL, k=3)] == ["open"]
    assert index.search("bonus", frozenset()) == []
    assert len(index.search("bonus", ALL | {"hr"}, k=10)) == 6


def test_hits_record_the_rank_of_each_method(index):
    assert index.search("gym", ALL)[0].ranks == {"bm25": 1, "trigrams": 1}


def test_evidence(index):
    question = "company pays gym"
    gym = next(s for s in index.sections if s.id == "benefits#gym")
    pets = next(s for s in index.sections if s.id == "office#pets")
    assert index.section_evidence(question, gym) == pytest.approx(1.0)
    assert index.section_evidence(question, pets) == 0
    assert 0 < index.section_evidence("gym zebra", gym) < 0.6
    assert index.evidence("what is the", {"gym"}) == 0


def test_embeddings_add_a_search_method_and_evidence():
    topics = {"dog": [1.0, 0.0], "puppy": [0.9, 0.1], "car": [0.0, 1.0]}
    calls = []

    def embed(texts):
        calls.append(len(texts))
        return np.array([next(v for word, v in topics.items() if word in text) for text in texts])

    index = SearchIndex([section("a", "car"), section("b", "dog")], embed)
    best = index.search("puppy", ALL)[0]
    assert (best.section.id, best.ranks) == ("b", {"embeddings": 1})
    assert index.section_evidence("puppy", best.section) > 0.9
    assert calls == [2, 1]


def test_invalid_use(index):
    with pytest.raises(ValueError, match="Unknown search method"):
        index.search("x", ALL, methods=["magic"])
    with pytest.raises(ValueError, match="at least one"):
        SearchIndex([])
