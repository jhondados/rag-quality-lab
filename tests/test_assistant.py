import json
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors

from rag_quality.assistant import Assistant, describe, parse_citations
from rag_quality.models import ModelError, create_generator, gemini_generate, ollama_embed, ollama_generate

ALL = frozenset({"all"})


def test_answers_quote_the_source(assistant):
    answer = assistant.ask("How much is the learning budget?", ALL)
    assert answer.status == "answered"
    assert [h.section.id for h in answer.cited] == ["benefits#learning-budget"]
    assert all(s.text in answer.cited[0].section.text for s in answer.statements)


def test_declines_do_not_reveal_that_a_document_is_hidden(assistant):
    hidden = describe(assistant.ask("What is the referral bonus?", ALL))
    missing = describe(assistant.ask("What is the capital of Australia?", ALL))
    assert hidden["status"] == missing["status"] == "declined"
    assert (hidden["text"], hidden["reason"]) == (missing["text"], missing["reason"])
    assert "referral" not in json.dumps(hidden["sources"]).lower()


def test_empty_results_are_declined(assistant):
    assert assistant.ask("???", ALL).status == "declined"
    assert assistant.ask("gym", frozenset()).hits == []


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("It is 120 [1]. Ask HR [1][2].", [("It is 120.", [1]), ("Ask HR.", [1, 2])]),
        ("It is 120. [2]", [("It is 120.", [2])]),
        ("It is 120.", None),
        ("It is 120 [1]. It is free.", None),
        ("It is 120 [4].", None),
        ("It is 120 [0].", None),
        ("NO ANSWER", None),
        ("", None),
    ],
)
def test_citations_must_exist_for_every_sentence(reply, expected):
    found = parse_citations(reply, 3)
    assert (found and [(s.text, s.citations) for s in found]) == expected


def test_model_answers(index):
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "You get 120 reais [1]."

    answer = Assistant(index, 0.5, generate=generate).ask("How much does the company pay for a gym?", ALL)
    assert answer.text == "You get 120 reais."
    assert "[1] Benefits, Gym" in prompts[0]
    assert Assistant(index, 0.5, generate=lambda p: "I guess 5.").ask("gym", ALL).status == "declined"


def test_model_is_not_called_without_evidence(index):
    def generate(prompt):
        raise AssertionError("must not be called")

    assert Assistant(index, 0.5, generate=generate).ask("capital of Australia", ALL).status == "declined"


def transport(status, body, seen):
    def handle(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handle)


def test_ollama():
    seen = []
    assert ollama_generate("m", transport(200, {"message": {"content": "Hi [1]."}}, seen))("prompt") == "Hi [1]."
    assert ollama_embed("e", transport(200, {"embeddings": [[1, 2]]}, seen))(["text"]).tolist() == [[1, 2]]
    assert [path for path, _ in seen] == ["/api/chat", "/api/embed"]
    assert seen[0][1]["messages"][1]["content"] == "prompt"
    with pytest.raises(ModelError):
        ollama_generate("m", transport(404, {}, seen))("prompt")


def test_gemini():
    def client(result):
        def generate_content(**kwargs):
            if isinstance(result, Exception):
                raise result
            return SimpleNamespace(text=result)

        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    assert gemini_generate("m", client("Hi [1]."))("prompt") == "Hi [1]."
    assert gemini_generate("m", client(None))("prompt") == ""
    with pytest.raises(ModelError):
        gemini_generate("m", client(errors.ServerError(503, {"error": {}})))("prompt")


def test_generator_names():
    assert create_generator(None) is None
    assert callable(create_generator("ollama:any"))
    with pytest.raises(ValueError, match="Unknown model"):
        create_generator("other")
