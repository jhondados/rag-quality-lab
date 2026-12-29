import pytest

from rag_quality.corpus import load_sections, load_yaml, parse_document
from rag_quality.text import normalize, sentences, similarity, stem, terms

DOCUMENT = "---\ntitle: T\ngroups: [all]\nstatus: {}\n---\n\n## First part\n\nOne.\nTwo.\n\n## Second\n\nThree.\n"


def test_sections_get_stable_ids():
    first, second = parse_document("doc", DOCUMENT.format("active"))
    assert (first.id, first.text, second.id) == ("doc#first-part", "One. Two.", "doc#second")


def test_archived_documents_are_not_searchable():
    assert parse_document("doc", DOCUMENT.format("archived")) == []
    assert not any(s.document_id == "travel-2024" for s in load_sections())


@pytest.mark.parametrize("raw", ["## No header\n\ntext", DOCUMENT.format("active").replace("[all]", "[]")])
def test_documents_without_groups_are_rejected(raw):
    with pytest.raises(ValueError):
        parse_document("doc", raw)


def test_every_group_belongs_to_a_role():
    used = set().union(*(s.groups for s in load_sections()))
    assert used == set().union(*load_yaml("settings.yaml")["roles"].values())


@pytest.mark.parametrize(
    "words", [("purchase", "purchases"), ("policy", "policies"), ("release", "released", "releases"), ("access",)]
)
def test_stem_joins_word_forms(words):
    assert len({stem(w) for w in words}) == 1


def test_text_helpers():
    assert normalize("São Paulo, 1,800 reais") == "sao paulo, 1800 reais"
    assert terms("What is the limit?") == ["limit"]
    assert sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]


@pytest.mark.parametrize(
    ("a", "b", "similar"),
    [("laptop", "laptp", True), ("laptop", "desk", False), ("120", "1200", False), ("gym", "gum", False)],
)
def test_similarity(a, b, similar):
    assert (similarity(a, b) > 0) is similar
