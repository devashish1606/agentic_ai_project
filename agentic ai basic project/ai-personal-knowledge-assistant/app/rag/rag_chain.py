"""LangChain prompt chains for question rewriting and grounded answers.

These chains are the RAG generation step. Retrieval happens earlier in the
LangGraph workflow; this module only fills the prompt and reads the model output.
"""

from __future__ import annotations

from typing import Any

from app.rag.prompt_templates import ANSWER_PROMPT, REWRITE_PROMPT, format_context
from app.utils.helpers import NOT_FOUND_MESSAGE, message_text


def rewrite_question(llm: Any, question: str, history: str) -> str:
    """Make a follow-up question understandable without the previous turn."""
    messages = REWRITE_PROMPT.format_messages(
        question=question,
        history=history or "None",
    )
    rewritten = message_text(llm.invoke(messages))
    return rewritten or question


def generate_answer(llm: Any, question: str, chunks: list[dict], history: str) -> str:
    """Ask the chat model to answer from retrieved chunks only."""
    messages = ANSWER_PROMPT.format_messages(
        question=question,
        context=format_context(chunks),
        history=history or "None",
    )
    answer = message_text(llm.invoke(messages))
    return answer or NOT_FOUND_MESSAGE
