import pytest

from rag_quality.assistant import Assistant
from rag_quality.corpus import load_sections
from rag_quality.retrieval import SearchIndex


@pytest.fixture(scope="session")
def index():
    return SearchIndex(load_sections())


@pytest.fixture
def assistant(index):
    return Assistant(index, threshold=0.5)
