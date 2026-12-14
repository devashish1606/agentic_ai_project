"""Tests for Chroma retrieval using a local fake embedding model.

These tests open a temporary Chroma database. They do not call OpenAI.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.rag.retriever import DocumentRetriever
from app.utils.exceptions import DuplicateDocumentError
from app.vector_store.chroma_store import ChromaStore
from tests.support import HashEmbeddings


def _chunk(source: str, text: str, index: int, page: int) -> Document:
    return Document(
        page_content=text,
        metadata={"source": source, "chunk_id": f"{source}::chunk::{index}", "page": page},
    )


def _release(store: ChromaStore) -> None:
    """Drop Chroma's process-wide client so the same folder can be reopened."""
    client = getattr(store._store, "_client", None)
    if client is not None and hasattr(client, "clear_system_cache"):
        client.clear_system_cache()
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    del store
    gc.collect()


def test_empty_store_reports_no_documents(tmp_path: Path) -> None:
    store = ChromaStore.create(tmp_path / "chroma", HashEmbeddings())

    result = DocumentRetriever(store, top_k=4).retrieve("What is the leave policy?")

    assert result.status == "no_documents"
    assert result.documents == []


def test_retriever_limits_results_and_keeps_metadata(tmp_path: Path) -> None:
    store = ChromaStore.create(tmp_path / "chroma", HashEmbeddings())
    store.add_chunks(
        [
            _chunk("handbook.txt", "Annual leave is 20 working days for every employee.", 0, 1),
            _chunk("handbook.txt", "Casual leave is 8 days and expires at year end.", 1, 2),
            _chunk("handbook.txt", "Sick leave is 10 days with a medical note after two days.", 2, 3),
        ]
    )

    result = DocumentRetriever(store, top_k=2).retrieve("How many annual leaves are allowed?")

    assert result.status == "ok"
    assert len(result.documents) == 2
    assert all(document.metadata["source"] == "handbook.txt" for document in result.documents)
    assert all(isinstance(document.metadata["page"], int) for document in result.documents)


def test_metadata_filter_limits_the_search_to_one_file(tmp_path: Path) -> None:
    store = ChromaStore.create(tmp_path / "chroma", HashEmbeddings())
    store.add_chunks([_chunk("leave.txt", "Annual leave is 20 working days.", 0, 1)])
    store.add_chunks([_chunk("office.txt", "The city office is closed on Sunday.", 0, 4)])

    documents = store.similarity_search("office hours", k=4, source_filter="leave.txt")

    assert documents
    assert {document.metadata["source"] for document in documents} == {"leave.txt"}


def test_duplicate_filename_is_not_indexed_again(tmp_path: Path) -> None:
    store = ChromaStore.create(tmp_path / "chroma", HashEmbeddings())
    chunks = [_chunk("handbook.txt", "Annual leave is 20 working days.", 0, 1)]
    assert store.add_chunks(chunks) == 1

    with pytest.raises(DuplicateDocumentError):
        store.add_chunks(chunks)

    assert store.chunk_count() == 1
    assert store.list_sources() == ["handbook.txt"]


def test_database_is_still_there_after_reopening(tmp_path: Path) -> None:
    directory = tmp_path / "chroma"
    store = ChromaStore.create(directory, HashEmbeddings())
    store.add_chunks([_chunk("handbook.txt", "Annual leave is 20 working days.", 0, 1)])
    _release(store)

    reopened = ChromaStore.create(directory, HashEmbeddings())

    assert reopened.chunk_count() == 1
    assert reopened.list_sources() == ["handbook.txt"]
    found = reopened.similarity_search("annual leave", k=1)
    assert found[0].metadata["source"] == "handbook.txt"
    assert "20 working days" in found[0].page_content
