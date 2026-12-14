"""Fetch the chunks most relevant to a question."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from app.vector_store.chroma_store import ChromaStore


@dataclass(frozen=True)
class RetrievalResult:
    """Documents found for a question, plus why the list may be empty.

    ``status`` is one of ``ok``, ``no_documents``, or ``no_matches``.
    """

    documents: list[Document]
    status: str


class DocumentRetriever:
    """Run a similarity search against the local Chroma collection."""

    def __init__(self, store: ChromaStore, top_k: int) -> None:
        self._store = store
        self._top_k = top_k

    def retrieve(self, query: str, source_filter: str | None = None) -> RetrievalResult:
        """Return the top matching chunks, or a clear empty result.

        ``source_filter`` limits the search to one filename. The chat workflow
        searches every indexed document. The filter is there for callers and
        tests that need a narrower search.
        """
        cleaned = query.strip()
        if not cleaned:
            return RetrievalResult(documents=[], status="no_matches")
        if self._store.chunk_count() == 0:
            return RetrievalResult(documents=[], status="no_documents")

        documents = self._store.similarity_search(
            cleaned,
            k=self._top_k,
            source_filter=source_filter,
        )
        if not documents:
            return RetrievalResult(documents=[], status="no_matches")
        return RetrievalResult(documents=documents, status="ok")
