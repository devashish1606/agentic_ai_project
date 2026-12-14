"""Store and search chunk embeddings in a local ChromaDB database.

The database is created once in ``CHROMA_DB_PATH`` and then reused. Starting
the app does not delete it. Uploaded filenames are stored in metadata so the
same file is not embedded twice by accident.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Set this before Chroma is imported so the demo does not send telemetry.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.utils.exceptions import DuplicateDocumentError, EmbeddingError, VectorStoreError
from app.utils.helpers import VECTOR_STORE_UNAVAILABLE_MESSAGE

COLLECTION_NAME = "knowledge_base"


def _open_chroma(persist_directory: Path, embeddings: Embeddings, use_cosine: bool) -> Chroma:
    kwargs: dict[str, Any] = {}
    if use_cosine:
        kwargs["collection_metadata"] = {"hnsw:space": "cosine"}
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
        **kwargs,
    )


class ChromaStore:
    """A small wrapper around LangChain's persistent Chroma vector store."""

    def __init__(self, vectorstore: Any) -> None:
        self._store = vectorstore

    @classmethod
    def create(cls, persist_directory: Path, embeddings: Embeddings) -> ChromaStore:
        """Open the on-disk database, creating the folder and collection if needed.

        ``PersistentClient`` writes to disk as data is added. There is no
        separate save step, and this method never calls ``delete_collection``.
        """
        persist_directory.mkdir(parents=True, exist_ok=True)
        try:
            vectorstore = _open_chroma(persist_directory, embeddings, use_cosine=True)
        except Exception:
            # Reopening an existing collection must not delete it. If it was
            # created earlier without cosine metadata, open it as it is.
            try:
                vectorstore = _open_chroma(persist_directory, embeddings, use_cosine=False)
            except Exception as exc:
                raise VectorStoreError(VECTOR_STORE_UNAVAILABLE_MESSAGE) from exc
        return cls(vectorstore)

    def chunk_count(self) -> int:
        data = self._get()
        return len(data.get("ids") or [])

    def list_sources(self) -> list[str]:
        """Return indexed filenames in first-seen order."""
        data = self._get()
        sources: list[str] = []
        for metadata in data.get("metadatas") or []:
            if not metadata:
                continue
            source = metadata.get("source")
            if source and source not in sources:
                sources.append(str(source))
        return sources

    def has_source(self, source: str) -> bool:
        data = self._get(where={"source": source})
        return bool(data.get("ids"))

    def add_chunks(self, chunks: list[Document]) -> int:
        """Embed and store chunks. Reject a filename that is already indexed."""
        if not chunks:
            raise VectorStoreError("There is no text to index.")
        source = str(chunks[0].metadata.get("source", ""))
        if source and self.has_source(source):
            raise DuplicateDocumentError(
                f"{source} is already indexed. To replace it, stop the app, "
                "delete the data/chroma_db folder, and upload the file again."
            )
        ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        try:
            self._store.add_documents(chunks, ids=ids)
        except EmbeddingError:
            self.delete_source(source)
            raise
        except Exception as exc:
            self.delete_source(source)
            raise VectorStoreError("Could not save documents to the vector database.") from exc
        return len(chunks)

    def similarity_search(
        self,
        query: str,
        k: int,
        source_filter: str | None = None,
    ) -> list[Document]:
        """Return the chunks whose embeddings are closest to the question."""
        search_filter = {"source": source_filter} if source_filter else None
        try:
            return self._store.similarity_search(query, k=k, filter=search_filter)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                "The vector database could not search your documents."
            ) from exc

    def delete_source(self, source: str) -> None:
        """Remove one filename. Used to roll back a failed upload."""
        if not source:
            return
        try:
            self._store.delete(where={"source": source})
        except Exception:
            # A failed cleanup should not hide the original upload error.
            return

    def _get(self, where: dict[str, str] | None = None) -> dict[str, Any]:
        try:
            return self._store.get(where=where, include=["metadatas", "documents"])
        except Exception as exc:
            raise VectorStoreError(VECTOR_STORE_UNAVAILABLE_MESSAGE) from exc
