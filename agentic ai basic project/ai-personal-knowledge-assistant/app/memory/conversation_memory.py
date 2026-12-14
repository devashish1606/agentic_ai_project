"""In-memory conversation checkpoints for one running app process.

LangGraph calls this object a checkpointer. ``MemorySaver`` is the built-in
in-memory implementation. Current LangGraph docs also call that class
``InMemorySaver``; ``MemorySaver`` is the same class, kept as an alias.

What is stored here is the graph state for each ``thread_id``: messages,
the latest answer, and the chunks retrieved on that turn. It is not the
document index. ChromaDB holds the documents. Streamlit session state holds
the bubbles drawn on screen.

This memory lives only while the Streamlit process is running. Restarting
the app, or using Streamlit's "Clear cache", drops every thread. Uploaded
documents in ChromaDB stay on disk.
"""

from __future__ import annotations

from uuid import uuid4

try:
    from langgraph.checkpoint.memory import MemorySaver
except ImportError:  # pragma: no cover - older or newer package layouts
    from langgraph.checkpoint.memory import InMemorySaver as MemorySaver


def create_checkpointer() -> MemorySaver:
    """Create a new in-memory checkpoint store."""
    return MemorySaver()


def new_thread_id() -> str:
    """Return an id that keeps one conversation separate from another."""
    return str(uuid4())


def thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Build the config LangGraph requires when a checkpointer is attached.

    Without a thread id, LangGraph cannot tell which conversation to load.
    """
    if not thread_id or not thread_id.strip():
        raise ValueError("A thread_id is required so conversations stay separate.")
    return {"configurable": {"thread_id": thread_id}}
