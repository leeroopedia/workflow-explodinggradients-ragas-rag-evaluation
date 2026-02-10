"""Tests for the keyword retriever."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.retriever import SimpleKeywordRetriever


def test_keyword_retriever_returns_top_k():
    retriever = SimpleKeywordRetriever()
    docs = [
        "The cat sat on the mat",
        "Dogs are great pets",
        "The cat and the dog played",
    ]
    retriever.fit(docs)
    results = retriever.get_top_k("cat", k=2)
    assert len(results) == 2
    # First result should be about cats
    assert results[0][1] >= results[1][1]


def test_keyword_retriever_empty_query():
    retriever = SimpleKeywordRetriever()
    retriever.fit(["some document"])
    results = retriever.get_top_k("", k=1)
    assert len(results) == 1
    assert results[0][1] == 0.0


def test_keyword_retriever_no_match():
    retriever = SimpleKeywordRetriever()
    retriever.fit(["apples and oranges"])
    results = retriever.get_top_k("zebra", k=1)
    assert results[0][1] == 0.0


def test_keyword_retriever_fit_replaces_documents():
    retriever = SimpleKeywordRetriever()
    retriever.fit(["first doc"])
    assert len(retriever.documents) == 1
    retriever.fit(["second doc", "third doc"])
    assert len(retriever.documents) == 2
