"""Read PDF and TXT files into LangChain documents.

A document here is one piece of extracted text plus metadata. A PDF becomes
one document per page. A TXT file becomes one document for the whole file.
"""

from __future__ import annotations

import warnings
from pathlib import Path

# LangChain still ships PyPDFLoader and TextLoader here. The package prints a
# sunset warning on import; the loader classes themselves are what this project uses.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="`langchain-community` is being sunset.*",
        category=DeprecationWarning,
    )
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from app.utils.exceptions import (
    DocumentLoadError,
    EmptyDocumentError,
    UnsupportedDocumentError,
)


def load_document(file_path: Path) -> list[Document]:
    """Extract text and attach the filename and page number.

    Page numbers stored here are 1-based because that is what people expect
    to see. PyPDFLoader itself counts pages from 0.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File not found: {path.name}")
    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"{path.name} is empty.")

    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        elif suffix == ".txt":
            loaded = TextLoader(str(path), encoding="utf-8").load()
        else:
            raise UnsupportedDocumentError("Only PDF and TXT files are supported.")
    except (UnsupportedDocumentError, EmptyDocumentError):
        raise
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(
            f"{path.name} is not valid UTF-8 text. Save the file as UTF-8 and try again."
        ) from exc
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read {path.name}. The file may be corrupted, empty, or password-protected."
        ) from exc

    documents: list[Document] = []
    for item in loaded:
        text = (item.page_content or "").replace("\ufeff", "").strip()
        if not text:
            continue
        metadata: dict[str, str | int] = {"source": path.name}
        # Keep the filename only. A full laptop path would break the demo on another computer.
        page = item.metadata.get("page")
        if isinstance(page, int):
            metadata["page"] = page + 1
        documents.append(Document(page_content=text, metadata=metadata))

    if not documents:
        raise EmptyDocumentError(f"{path.name} has no readable text.")
    return documents
