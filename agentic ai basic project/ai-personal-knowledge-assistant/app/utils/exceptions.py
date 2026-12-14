"""Errors whose messages are safe to show in the interface.

These exceptions never include API keys. Callers should show ``str(error)``
to the user and leave the original traceback in the terminal.
"""

from __future__ import annotations


class AppError(Exception):
    """Base class for errors the interface can show directly."""


class ConfigError(AppError):
    """The .env file or another setting is invalid."""


class MissingAPIKeyError(AppError):
    """OPENAI_API_KEY is missing or still set to the example placeholder."""


class LLMServiceError(AppError):
    """The chat model request failed."""


class EmbeddingError(AppError):
    """The embedding request failed."""


class VectorStoreError(AppError):
    """The local vector database could not be read or updated."""


class DocumentLoadError(AppError):
    """A file could not be read."""


class EmptyDocumentError(DocumentLoadError):
    """The file exists but has no readable text."""


class UnsupportedDocumentError(DocumentLoadError):
    """The file type is not PDF or TXT."""


class DuplicateDocumentError(AppError):
    """This filename is already stored in the vector database."""
