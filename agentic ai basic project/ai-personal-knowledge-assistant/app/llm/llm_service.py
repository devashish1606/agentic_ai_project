"""OpenAI chat model used by the LangGraph nodes.

The API key is read by the caller from the environment and passed in.
This module never hardcodes a key and never returns the key in an error.
"""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from app.rag.rag_chain import generate_answer, rewrite_question
from app.utils.exceptions import LLMServiceError, MissingAPIKeyError
from app.utils.helpers import MISSING_API_KEY_MESSAGE, api_key_is_configured, public_api_error


class LLMService:
    """A small wrapper around LangChain's ChatOpenAI client."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        client: Any | None = None,
        timeout: int = 60,
    ) -> None:
        self.model = model
        if client is not None:
            # Tests inject a fake client so they never call OpenAI.
            self._llm = client
            return
        if not api_key_is_configured(api_key):
            raise MissingAPIKeyError(MISSING_API_KEY_MESSAGE)
        self._llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=0,
            timeout=timeout,
            max_retries=1,
        )

    def rewrite_question(self, question: str, history: str) -> str:
        """Rewrite a follow-up into a standalone search query."""
        try:
            return rewrite_question(self._llm, question, history)
        except Exception as exc:
            raise LLMServiceError(public_api_error(exc)) from exc

    def answer_question(self, question: str, chunks: list[dict], history: str) -> str:
        """Generate an answer that is limited to the retrieved chunks."""
        try:
            return generate_answer(self._llm, question, chunks, history)
        except Exception as exc:
            raise LLMServiceError(public_api_error(exc)) from exc
