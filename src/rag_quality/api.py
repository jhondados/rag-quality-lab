"""HTTP API and web pages."""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_quality import __version__
from rag_quality.assistant import Assistant, describe
from rag_quality.corpus import load_yaml
from rag_quality.evaluation import evaluate, role_groups
from rag_quality.models import ModelError

WEB = Path(__file__).parent / "web"
log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    role: str


def create_app(assistant: Assistant | None = None) -> FastAPI:
    app = FastAPI(title="RAG Quality Lab", version=__version__)
    helper = assistant or Assistant.from_environment()

    def groups_of(role: str) -> frozenset[str]:
        # The role comes from the page, because this is a demo. A real system must take it from a verified login.
        if role not in load_yaml("settings.yaml")["roles"]:
            raise HTTPException(422, f"Unknown role: {role}.")
        return role_groups(role)

    @cache
    def report() -> dict[str, Any]:
        # The page measures extractive answers only. Use the command line to evaluate a language model.
        return evaluate(Assistant(helper.index, helper.threshold, helper.top_k))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "roles": list(load_yaml("settings.yaml")["roles"]),
            "threshold": helper.threshold,
            "uses_model": helper.generate is not None,
        }

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        try:
            return describe(helper.ask(request.question.strip(), groups_of(request.role)))
        except ModelError as error:
            log.exception("The model service failed")
            raise HTTPException(502, "The model service is not available.") from error

    @app.get("/api/documents")
    def documents(role: str) -> list[dict[str, Any]]:
        groups = groups_of(role)
        found: dict[str, dict[str, Any]] = {}
        for s in helper.index.sections:
            if s.groups & groups:
                entry = found.setdefault(s.document_id, {"id": s.document_id, "title": s.document, "sections": []})
                entry["sections"].append({"id": s.id, "heading": s.heading, "text": s.text})
        return list(found.values())

    @app.get("/api/quality")
    def quality() -> dict[str, Any]:
        return report()

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
