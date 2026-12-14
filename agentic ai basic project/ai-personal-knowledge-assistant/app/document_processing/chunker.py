"""Split long documents into overlapping chunks.

Chunking is required for RAG because an embedding represents one block of
text, and a search returns those blocks to the model. A whole handbook is
usually too long to embed as one useful unit and too long to send to the
model on every question. Overlap keeps a sentence that falls on a boundary
from being cut away from the words around it.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.utils.exceptions import EmptyDocumentError


def chunk_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split documents and copy source, page, and chunk id onto every chunk.

    PyPDFLoader gives us one document per page, so a chunk keeps the page it
    came from. ``RecursiveCharacterTextSplitter`` prefers paragraph and
    sentence breaks before it cuts in the middle of a word.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    split_documents = splitter.split_documents(documents)

    chunks: list[Document] = []
    for index, chunk in enumerate(split_documents):
        text = chunk.page_content.strip()
        if not text:
            continue
        source = str(chunk.metadata.get("source", "unknown"))
        metadata: dict[str, str | int] = {
            "source": source,
            "chunk_id": f"{source}::chunk::{index}",
        }
        page = chunk.metadata.get("page")
        if isinstance(page, int):
            metadata["page"] = page
        start_index = chunk.metadata.get("start_index")
        if isinstance(start_index, int):
            metadata["start_index"] = start_index
        chunks.append(Document(page_content=text, metadata=metadata))

    if not chunks:
        raise EmptyDocumentError("Chunking produced no text.")
    return chunks
