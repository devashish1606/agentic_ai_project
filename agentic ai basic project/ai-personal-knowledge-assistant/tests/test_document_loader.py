"""Tests for PDF and TXT loading. No API key is required."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.document_processing.loader import load_document
from app.utils.exceptions import DocumentLoadError, EmptyDocumentError, UnsupportedDocumentError
from tests.support import build_pdf


def test_txt_loader_keeps_filename_and_text(tmp_path: Path) -> None:
    path = tmp_path / "handbook.txt"
    path.write_text("Annual leave is 20 working days.\n", encoding="utf-8")

    documents = load_document(path)

    assert len(documents) == 1
    assert documents[0].page_content == "Annual leave is 20 working days."
    assert documents[0].metadata["source"] == "handbook.txt"
    assert "page" not in documents[0].metadata
    assert str(tmp_path) not in documents[0].metadata["source"]


def test_pdf_loader_keeps_filename_and_page_number(tmp_path: Path) -> None:
    path = tmp_path / "Employee_Handbook.pdf"
    path.write_bytes(build_pdf("Casual leave is 8 days."))

    documents = load_document(path)

    assert len(documents) == 1
    assert "Casual leave is 8 days." in documents[0].page_content
    assert documents[0].metadata["source"] == "Employee_Handbook.pdf"
    assert documents[0].metadata["page"] == 1


def test_empty_txt_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("   \n\t", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_zero_byte_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "blank.txt"
    path.write_bytes(b"")

    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(UnsupportedDocumentError):
        load_document(path)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError):
        load_document(tmp_path / "missing.txt")


def test_corrupted_pdf_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not a real pdf")

    with pytest.raises(DocumentLoadError):
        load_document(path)


def test_pdf_without_text_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    path.write_bytes(build_pdf(""))

    with pytest.raises(DocumentLoadError):
        load_document(path)
