"""Tests for document chunking and metadata. No API key is required."""

from __future__ import annotations

from langchain_core.documents import Document

from app.document_processing.chunker import chunk_documents


def test_chunks_preserve_source_page_and_gain_chunk_ids() -> None:
    document = Document(
        page_content="Annual leave " * 200,
        metadata={"source": "Employee_Handbook.pdf", "page": 3},
    )

    chunks = chunk_documents([document], chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    for chunk in chunks:
        assert chunk.metadata["source"] == "Employee_Handbook.pdf"
        assert chunk.metadata["page"] == 3
        assert chunk.metadata["chunk_id"].startswith("Employee_Handbook.pdf::chunk::")
        assert chunk.page_content.strip()


def test_overlap_keeps_text_from_the_previous_chunk() -> None:
    text = "A" * 500 + "B" * 500 + "C" * 500
    document = Document(page_content=text, metadata={"source": "notes.txt"})

    chunks = chunk_documents([document], chunk_size=600, chunk_overlap=100)

    assert len(chunks) >= 2
    assert chunks[0].page_content[-100:] == chunks[1].page_content[:100]
    assert "page" not in chunks[0].metadata


def test_short_text_stays_in_one_chunk() -> None:
    document = Document(
        page_content="Casual leave cannot be carried forward.",
        metadata={"source": "leave.txt", "page": 1},
    )

    chunks = chunk_documents([document], chunk_size=1000, chunk_overlap=200)

    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_id"] == "leave.txt::chunk::0"
    assert chunks[0].metadata["page"] == 1
