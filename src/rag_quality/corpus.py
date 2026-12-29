"""Load documents and split them into sections."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

import yaml


@dataclass(frozen=True)
class Section:
    id: str
    document_id: str
    document: str
    heading: str
    text: str
    groups: frozenset[str]

    @property
    def search_text(self) -> str:
        """The title and heading often hold the words that people search for."""
        return f"{self.document}. {self.heading}. {self.text}"


def parse_document(document_id: str, raw: str) -> list[Section]:
    """Return one section per level 2 heading. Archived documents return nothing."""
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw.replace("\r\n", "\n"), re.S)
    if not match:
        raise ValueError(f"{document_id}: the header is missing.")
    header = yaml.safe_load(match[1])
    if not header.get("groups"):
        raise ValueError(f"{document_id}: the document has no groups.")
    if header["status"] != "active":
        return []
    sections = []
    for part in re.split(r"^## ", match[2], flags=re.M)[1:]:
        heading, _, text = part.partition("\n")
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        sections.append(
            Section(
                f"{document_id}#{slug}",
                document_id,
                header["title"],
                heading.strip(),
                " ".join(text.split()),
                frozenset(header["groups"]),
            )
        )
    return sections


def _data():
    return resources.files("rag_quality").joinpath("data")


@cache
def load_sections() -> tuple[Section, ...]:
    files = sorted(_data().joinpath("docs").iterdir(), key=lambda f: f.name)
    return tuple(s for f in files for s in parse_document(f.name.removesuffix(".md"), f.read_text(encoding="utf-8")))


@cache
def load_yaml(name: str) -> Any:
    return yaml.safe_load(_data().joinpath(name).read_text(encoding="utf-8"))
