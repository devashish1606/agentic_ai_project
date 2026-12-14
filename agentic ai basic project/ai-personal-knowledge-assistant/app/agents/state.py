"""State passed between the LangGraph nodes.

Each key is a channel. Nodes return only the keys they change. ``messages``
uses the ``add_messages`` reducer, so a new message is appended to the
conversation instead of replacing it. Every other key uses the default
behavior: the new value replaces the old one.
"""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class GraphState(TypedDict, total=False):
    """Shared state for one question inside one conversation thread.

    ``messages`` is the checkpointed conversation. It is not the same thing as
    the ChromaDB index, and it is not the same thing as the chat bubbles in
    Streamlit. The bubbles also keep the source snippets for display.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    standalone_question: str
    needs_retrieval: bool
    context: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    retrieval_status: str
    answer: str
    error: str
