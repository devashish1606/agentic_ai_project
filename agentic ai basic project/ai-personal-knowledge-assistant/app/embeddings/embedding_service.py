"""Create embeddings through LangChain's OpenAI integration.

An embedding is a list of numbers that represents the meaning of a piece of
text. Similar meanings land near each other, so a question and a relevant
paragraph can be matched even when they do not share the same words. The
vector database stores these numbers. It does not store a second copy of the
answer; the original chunk text stays beside the embedding.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.utils.exceptions import EmbeddingError, MissingAPIKeyError
from app.utils.helpers import MISSING_API_KEY_MESSAGE, api_key_is_configured, public_api_error


class SafeOpenAIEmbeddings(Embeddings):
    """LangChain embeddings object that turns API failures into safe errors."""

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key_is_configured(api_key):
            raise MissingAPIKeyError(MISSING_API_KEY_MESSAGE)
        self._inner = OpenAIEmbeddings(model=model, api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return self._inner.embed_documents(list(texts))
        except Exception as exc:
            raise EmbeddingError(public_api_error(exc)) from exc

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._inner.embed_query(text)
        except Exception as exc:
            raise EmbeddingError(public_api_error(exc)) from exc


class EmbeddingService:
    """Wrap OpenAI embeddings for both indexing and question search."""

    def __init__(self, api_key: str, model: str) -> None:
        self.model = model
        self.embeddings = SafeOpenAIEmbeddings(api_key=api_key, model=model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks before they are stored."""
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed one user question so it can be compared with stored chunks."""
        return self.embeddings.embed_query(text)
