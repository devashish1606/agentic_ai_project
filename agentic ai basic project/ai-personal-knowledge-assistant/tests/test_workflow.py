"""Tests for the LangGraph workflow and conversation memory.

The chat model and the retriever are fakes. No API key and no network call.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.agents.workflow import ask, build_workflow
from app.llm.llm_service import LLMService
from app.memory.conversation_memory import create_checkpointer, new_thread_id, thread_config
from app.utils.exceptions import MissingAPIKeyError
from app.utils.helpers import GREETING_MESSAGE, NO_DOCUMENTS_MESSAGE, NOT_FOUND_MESSAGE
from tests.support import ScriptedChatModel, StubRetriever


def _document() -> Document:
    return Document(
        page_content="Employees receive 20 annual leaves. Up to 5 can be carried forward.",
        metadata={
            "source": "Employee_Handbook.pdf",
            "page": 2,
            "chunk_id": "Employee_Handbook.pdf::chunk::0",
        },
    )


def _graph(retriever: StubRetriever, model: ScriptedChatModel | None = None):
    chat_model = model or ScriptedChatModel()
    graph = build_workflow(
        retriever=retriever,
        llm=LLMService(client=chat_model, model="fake"),
        checkpointer=create_checkpointer(),
    )
    return graph, chat_model


def test_llm_service_rejects_a_missing_key() -> None:
    with pytest.raises(MissingAPIKeyError):
        LLMService(api_key="")
    with pytest.raises(MissingAPIKeyError):
        LLMService(api_key="your_api_key_here")


def test_answer_includes_source_metadata() -> None:
    retriever = StubRetriever(status="ok", documents=[_document()])
    graph, model = _graph(retriever)

    result = ask(graph, "What is the annual leave policy?", new_thread_id())

    assert result["answer"] == "Employees receive 20 annual leaves."
    assert result["sources"][0]["source"] == "Employee_Handbook.pdf"
    assert result["sources"][0]["page"] == 2
    assert retriever.queries == ["What is the annual leave policy?"]
    assert model.rewrite_calls == 0
    assert model.answer_calls == 1


def test_follow_up_uses_history_and_the_same_thread() -> None:
    retriever = StubRetriever(status="ok", documents=[_document()])
    graph, model = _graph(retriever)
    thread_id = new_thread_id()

    ask(graph, "What is the annual leave policy?", thread_id)
    ask(graph, "Can I carry them forward?", thread_id)

    assert retriever.queries[0] == "What is the annual leave policy?"
    assert retriever.queries[1] == "annual leave carry forward policy"
    assert model.rewrite_calls == 1
    messages = graph.get_state(thread_config(thread_id)).values["messages"]
    contents = [message.content for message in messages]
    assert contents[0] == "What is the annual leave policy?"
    assert "Can I carry them forward?" in contents
    assert len(contents) == 4


def test_conversations_do_not_share_memory() -> None:
    retriever = StubRetriever(status="ok", documents=[_document()])
    graph, _model = _graph(retriever)
    leave_thread = new_thread_id()
    home_thread = new_thread_id()

    ask(graph, "What is the annual leave policy?", leave_thread)
    ask(graph, "What is the work from home policy?", home_thread)

    leave_messages = graph.get_state(thread_config(leave_thread)).values["messages"]
    home_messages = graph.get_state(thread_config(home_thread)).values["messages"]
    leave_text = [message.content for message in leave_messages]
    home_text = [message.content for message in home_messages]

    assert leave_text[0] == "What is the annual leave policy?"
    assert "What is the work from home policy?" not in leave_text
    assert home_text[0] == "What is the work from home policy?"
    assert "What is the annual leave policy?" not in home_text
    assert len(leave_text) == 2
    assert len(home_text) == 2


def test_greeting_skips_retrieval_and_the_model() -> None:
    retriever = StubRetriever(status="ok", documents=[_document()])
    graph, model = _graph(retriever)

    result = ask(graph, "Hello", new_thread_id())

    assert result["answer"] == GREETING_MESSAGE
    assert result["sources"] == []
    assert retriever.queries == []
    assert model.answer_calls == 0


def test_no_documents_does_not_invent_an_answer() -> None:
    retriever = StubRetriever(status="no_documents")
    graph, model = _graph(retriever)

    result = ask(graph, "What is the annual leave policy?", new_thread_id())

    assert result["answer"] == NO_DOCUMENTS_MESSAGE
    assert model.answer_calls == 0


def test_no_matching_chunks_does_not_invent_an_answer() -> None:
    retriever = StubRetriever(status="no_matches")
    graph, model = _graph(retriever)

    result = ask(graph, "What is the sabbatical policy?", new_thread_id())

    assert result["answer"] == NOT_FOUND_MESSAGE
    assert result["sources"] == []
    assert model.answer_calls == 0
