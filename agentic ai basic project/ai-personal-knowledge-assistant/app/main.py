"""Streamlit interface for the personal knowledge assistant.

Three kinds of memory show up in this file, and they are not interchangeable:

1. ``st.session_state["messages"]`` is the chat on screen, including sources.
2. The LangGraph ``MemorySaver`` remembers messages for one ``thread_id``.
3. ChromaDB remembers document chunks on disk between app restarts.

Restarting Streamlit clears 1 and 2. It does not clear 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.agents.workflow import ask, build_workflow
from app.config.settings import get_settings
from app.document_processing.chunker import chunk_documents
from app.document_processing.loader import load_document
from app.embeddings.embedding_service import EmbeddingService
from app.llm.llm_service import LLMService
from app.memory.conversation_memory import create_checkpointer, new_thread_id
from app.rag.retriever import DocumentRetriever
from app.utils.exceptions import AppError
from app.utils.helpers import (
    MAX_UPLOAD_BYTES,
    MISSING_API_KEY_MESSAGE,
    VECTOR_STORE_UNAVAILABLE_MESSAGE,
    format_source_label,
    safe_filename,
)
from app.vector_store.chroma_store import ChromaStore


def main() -> None:
    st.set_page_config(page_title="Ask my files", layout="centered")
    _init_session()
    try:
        settings = get_settings()
    except AppError as exc:
        st.error(str(exc))
        return

    store = _open_store(settings) if settings.api_key_configured else None
    _render_sidebar(settings, store)
    _render_chat(settings, store)


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = new_thread_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []


@st.cache_resource
def _get_checkpointer():
    """Keep one checkpointer for the life of the Streamlit process.

    A new object on every rerun would forget the conversation immediately,
    because Streamlit runs this script again after each click.
    """
    return create_checkpointer()


@st.cache_resource
def _get_store(api_key: str, embedding_model: str, chroma_path: str) -> ChromaStore:
    embeddings = EmbeddingService(api_key=api_key, model=embedding_model)
    return ChromaStore.create(Path(chroma_path), embeddings.embeddings)


def _open_store(settings):
    try:
        return _get_store(
            settings.openai_api_key,
            settings.embedding_model,
            str(settings.chroma_db_path),
        )
    except AppError as exc:
        st.error(str(exc))
        return None


def _render_sidebar(settings, store: ChromaStore | None) -> None:
    with st.sidebar:
        st.markdown("**Files**")
        uploaded_files = st.file_uploader(
            "Add a pdf or txt",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        if st.button("Save", type="primary"):
            for level, message in _process_uploads(uploaded_files, settings, store):
                _show_notice(level, message)

        sources, chunk_count, database_ok = _library_status(settings, store)
        if sources:
            for source in sources:
                st.write(source)
        else:
            st.caption("Nothing saved yet.")

        if st.button("New chat"):
            _reset_conversation()
            st.rerun()

        st.caption(_status_line(settings, sources, chunk_count, database_ok))


def _library_status(settings, store: ChromaStore | None) -> tuple[list[str], int, bool]:
    """Read the file list without letting a database error take down the page."""
    if not settings.api_key_configured or store is None:
        return [], 0, store is not None
    try:
        return store.list_sources(), store.chunk_count(), True
    except AppError:
        return [], 0, False


def _status_line(settings, sources: list[str], chunk_count: int, database_ok: bool) -> str:
    if not settings.api_key_configured:
        return "API key is not set."
    if not database_ok:
        return "Saved files couldn't be opened."
    file_word = "file" if len(sources) == 1 else "files"
    return f"{len(sources)} {file_word} · {chunk_count} passages"


def _process_uploads(uploaded_files, settings, store: ChromaStore | None) -> list[tuple[str, str]]:
    """Index uploaded PDF and TXT files. Returns notice level and message pairs."""
    if not settings.api_key_configured:
        return [("error", MISSING_API_KEY_MESSAGE)]
    if store is None:
        return [("error", VECTOR_STORE_UNAVAILABLE_MESSAGE)]
    if not uploaded_files:
        return [("info", "Pick a file first.")]

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    notices: list[tuple[str, str]] = []
    for uploaded in uploaded_files:
        notices.append(_index_one_file(uploaded, settings, store))
    return notices


def _show_notice(level: str, message: str) -> None:
    if level == "success":
        st.success(message)
    elif level == "info":
        st.info(message)
    else:
        st.error(message)


def _index_one_file(uploaded, settings, store: ChromaStore) -> tuple[str, str]:
    destination: Path | None = None
    try:
        filename = safe_filename(uploaded.name)
        data = uploaded.getvalue()
        if not data:
            raise AppError(f"{filename} is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise AppError(f"{filename} is over 20 MB.")
        if store.has_source(filename):
            raise AppError(
                f"{filename} is already saved. Delete data/chroma_db if you want to replace it."
            )
        destination = settings.uploads_dir / filename
        destination.write_bytes(data)
        documents = load_document(destination)
        chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
        store.add_chunks(chunks)
        return "success", f"Saved {filename}."
    except AppError as exc:
        if destination is not None and destination.exists():
            destination.unlink(missing_ok=True)
        return "error", str(exc)
    except Exception:
        if destination is not None and destination.exists():
            destination.unlink(missing_ok=True)
        return "error", f"Couldn't read {uploaded.name}. If it's a pdf, it may be scanned or locked."


def _render_chat(settings, store: ChromaStore | None) -> None:
    st.header("Ask my files")
    if not st.session_state.messages:
        st.caption("Add a pdf or txt, then ask something from it.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            _show_sources(message.get("sources") or [])

    submission = st.chat_input(
        "Ask about your files",
        accept_file="multiple",
        file_type=["pdf", "txt"],
        max_upload_size=20,
    )
    if submission is None:
        return

    uploaded_files = list(submission.files or [])
    question = (submission.text or "").strip()
    if uploaded_files:
        for level, message in _process_uploads(uploaded_files, settings, store):
            _show_notice(level, message)
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Looking..."):
            response = _answer(question, settings, store)
        st.markdown(response["content"])
        _show_sources(response["sources"])
    st.session_state.messages.append(response)


def _answer(question: str, settings, store: ChromaStore | None) -> dict:
    if not settings.api_key_configured:
        return {"role": "assistant", "content": MISSING_API_KEY_MESSAGE, "sources": []}
    if store is None:
        return {
            "role": "assistant",
            "content": VECTOR_STORE_UNAVAILABLE_MESSAGE,
            "sources": [],
        }
    try:
        graph = build_workflow(
            retriever=DocumentRetriever(store, settings.retrieval_top_k),
            llm=LLMService(api_key=settings.openai_api_key, model=settings.openai_model),
            checkpointer=_get_checkpointer(),
        )
        result = ask(graph, question, st.session_state.thread_id)
        content = result["answer"] or "Nothing came back. Try again."
        return {"role": "assistant", "content": content, "sources": result["sources"]}
    except AppError as exc:
        return {"role": "assistant", "content": str(exc), "sources": []}
    except Exception:
        return {
            "role": "assistant",
            "content": "Something went wrong. Try again.",
            "sources": [],
        }


def _show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    st.caption(" · ".join(format_source_label(source) for source in sources))


def _reset_conversation() -> None:
    """Drop the on-screen chat and switch to a new LangGraph thread.

    The old thread remains inside MemorySaver until the app stops, but this
    screen will not send new questions to it. Indexed documents are kept.
    """
    st.session_state.thread_id = new_thread_id()
    st.session_state.messages = []


if __name__ == "__main__":
    main()
