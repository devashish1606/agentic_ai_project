"""Test helpers. Nothing in this module calls OpenAI."""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from app.rag.retriever import RetrievalResult


def build_pdf(text: str) -> bytes:
    """Build a one-page PDF whose text PyPDF can extract. No extra library required."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 18 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_start = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(output)


class HashEmbeddings(Embeddings):
    """Deterministic stand-in for OpenAI embeddings."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255.0 for byte in digest[:16]]


class ScriptedChatModel:
    """Return fixed chat replies so workflow tests never touch the network."""

    def __init__(self) -> None:
        self.rewrite_calls = 0
        self.answer_calls = 0

    def invoke(self, messages):
        system = messages[0].content
        if "standalone search query" in system:
            self.rewrite_calls += 1
            return AIMessage(content="annual leave carry forward policy")
        self.answer_calls += 1
        return AIMessage(content="Employees receive 20 annual leaves.")


class StubRetriever:
    """Retriever double that records the query the graph decided to search."""

    def __init__(self, status: str = "ok", documents: list[Document] | None = None) -> None:
        self.status = status
        self.documents = documents or []
        self.queries: list[str] = []

    def retrieve(self, query: str, source_filter: str | None = None) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(documents=list(self.documents), status=self.status)
