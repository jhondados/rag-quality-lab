import json

import pytest
from fastapi.testclient import TestClient

from rag_quality.api import create_app
from rag_quality.assistant import Assistant
from rag_quality.cli import main
from rag_quality.models import ModelError


@pytest.fixture
def client(assistant):
    return TestClient(create_app(assistant))


def ask(client, question, role="employee"):
    return client.post("/api/ask", json={"question": question, "role": role})


def test_same_question_depends_on_the_role(client):
    question = "How much does on-call duty pay per week?"
    assert ask(client, question).json()["status"] == "declined"
    answer = ask(client, question, "engineer").json()
    assert "900 reais" in answer["text"]
    assert answer["sources"][0]["cited"] is True


def test_documents_follow_permissions(client):
    def ids(role):
        return {d["id"] for d in client.get("/api/documents", params={"role": role}).json()}

    assert "salary-bands" not in ids("employee")
    assert "salary-bands" in ids("manager")
    assert "travel-2024" not in ids("manager")


def test_invalid_requests(client):
    assert ask(client, "gym", "admin").status_code == 422
    assert ask(client, "").status_code == 422
    assert ask(client, "x" * 501).status_code == 422
    assert client.get("/api/documents", params={"role": "admin"}).status_code == 422


def test_model_failure_hides_internal_details(index):
    def generate(prompt):
        raise ModelError("secret host name")

    response = ask(TestClient(create_app(Assistant(index, 0.5, generate=generate))), "gym")
    assert response.status_code == 502
    assert "secret" not in response.text


def test_pages(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/meta").json()["roles"][0] == "employee"
    assert "RAG Quality Lab" in client.get("/").text
    assert len(client.get("/api/quality").json()["questions"]) == 43


def test_cli(capsys):
    assert main(["ask", "How much is the learning budget?"]) == 0
    assert "[1] Benefits, Learning budget" in capsys.readouterr().out
    assert main(["ask", "How much does on-call duty pay per week?"]) == 0
    assert "did not find" in capsys.readouterr().out
    assert main(["eval", "--split", "dev"]) == 0
    assert "Hidden sections returned: 0" in capsys.readouterr().out
    assert main(["eval", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["split"] == "test"
    assert main(["eval", "--min-answers", "0.99"]) == 1
    assert main(["tune"]) == 0


def test_cli_reports_a_bad_model_name(monkeypatch, capsys):
    monkeypatch.setenv("RAG_MODEL", "other")
    assert main(["ask", "gym"]) == 2
    assert "Unknown model" in capsys.readouterr().err
