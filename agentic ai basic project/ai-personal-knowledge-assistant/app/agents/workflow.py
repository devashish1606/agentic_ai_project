"""A three-node LangGraph workflow for document questions.

The graph is a straight line with one branch:

    START -> question_analyzer -> document_retriever -> answer_generator -> END
                                 \\-> answer_generator -> END

A plain function could call the same three steps. LangGraph is used because
the steps are explicit nodes with shared state, a greeting can skip retrieval,
and ``MemorySaver`` reloads the previous messages for a ``thread_id`` on the
next question. That is what makes "Can I carry them forward?" possible.

There is one workflow, not a team of agents.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.state import GraphState
from app.llm.llm_service import LLMService
from app.memory.conversation_memory import MemorySaver, thread_config
from app.rag.retriever import DocumentRetriever
from app.utils.exceptions import EmbeddingError, LLMServiceError, VectorStoreError
from app.utils.helpers import (
    GREETING_MESSAGE,
    NO_DOCUMENTS_MESSAGE,
    NOT_FOUND_MESSAGE,
    document_to_dict,
    format_history,
    is_greeting,
    sources_from_chunks,
)
from langgraph.graph import END, START, StateGraph


def build_workflow(
    retriever: DocumentRetriever,
    llm: LLMService,
    checkpointer: MemorySaver,
):
    """Compile the question-answering graph with conversation checkpoints."""

    def question_analyzer(state: GraphState) -> dict:
        """Turn the latest user message into a decision and a search query.

        The first question in a thread is used as-is. A later question is
        rewritten with the checkpointed history so "them" can mean "annual
        leaves" from the previous turn. Greetings do not search the documents.
        """
        question = (state.get("question") or _latest_question(state)).strip()
        if not question:
            message = "Please enter a question about your uploaded documents."
            return {"question": question, "error": message, "needs_retrieval": False}

        if is_greeting(question):
            return {
                "question": question,
                "standalone_question": question,
                "needs_retrieval": False,
                "error": "",
                "context": [],
                "sources": [],
                "retrieval_status": "skipped",
            }

        history = format_history(state.get("messages", []))
        standalone = question
        if history.strip():
            try:
                standalone = llm.rewrite_question(question, history).strip() or question
            except LLMServiceError as exc:
                return {
                    "question": question,
                    "standalone_question": question,
                    "needs_retrieval": False,
                    "error": str(exc),
                }
        return {
            "question": question,
            "standalone_question": standalone,
            "needs_retrieval": True,
            "error": "",
        }

    def document_retriever(state: GraphState) -> dict:
        """Embed the search query and load the closest chunks from ChromaDB."""
        if state.get("error"):
            return {}
        try:
            result = retriever.retrieve(state.get("standalone_question", ""))
        except (EmbeddingError, VectorStoreError) as exc:
            return {
                "context": [],
                "sources": [],
                "retrieval_status": "error",
                "error": str(exc),
            }
        context = [document_to_dict(document) for document in result.documents]
        return {
            "context": context,
            "sources": sources_from_chunks(context),
            "retrieval_status": result.status,
            "error": "",
        }

    def answer_generator(state: GraphState) -> dict:
        """Write the final answer from retrieved context, or say it was not found."""
        if state.get("error"):
            return _final(str(state["error"]), [])

        if not state.get("needs_retrieval", False):
            return _final(GREETING_MESSAGE, [])

        status = state.get("retrieval_status", "")
        context = state.get("context") or []
        if status == "no_documents":
            return _final(NO_DOCUMENTS_MESSAGE, [])
        if status != "ok" or not context:
            return _final(NOT_FOUND_MESSAGE, [])

        history = format_history(state.get("messages", []))
        try:
            answer = llm.answer_question(state.get("question", ""), context, history)
        except LLMServiceError as exc:
            return _final(str(exc), state.get("sources") or [])
        return _final(answer, sources_from_chunks(context))

    def route_after_analysis(state: GraphState) -> str:
        """Skip retrieval for greetings and for errors that already have a message."""
        if state.get("error") or not state.get("needs_retrieval", False):
            return "answer_generator"
        return "document_retriever"

    graph = StateGraph(GraphState)
    graph.add_node("question_analyzer", question_analyzer)
    graph.add_node("document_retriever", document_retriever)
    graph.add_node("answer_generator", answer_generator)
    graph.add_edge(START, "question_analyzer")
    graph.add_conditional_edges(
        "question_analyzer",
        route_after_analysis,
        {
            "document_retriever": "document_retriever",
            "answer_generator": "answer_generator",
        },
    )
    graph.add_edge("document_retriever", "answer_generator")
    graph.add_edge("answer_generator", END)
    return graph.compile(checkpointer=checkpointer)


def ask(graph, question: str, thread_id: str) -> dict:
    """Run one user question through the graph and return the public result."""
    result = graph.invoke(
        {
            "question": question,
            "messages": [HumanMessage(content=question)],
        },
        thread_config(thread_id),
    )
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources") or [],
        "error": result.get("error") or "",
    }


def _final(answer: str, sources: list[dict]) -> dict:
    return {
        "answer": answer,
        "sources": sources,
        "error": "",
        "messages": [AIMessage(content=answer, additional_kwargs={"sources": sources})],
    }


def _latest_question(state: GraphState) -> str:
    messages = state.get("messages") or []
    if not messages:
        return ""
    latest = messages[-1]
    if getattr(latest, "type", "") == "human":
        return str(getattr(latest, "content", ""))
    return ""
