"""Prompts used by the retrieval workflow.

The answer prompt is deliberately strict: the model may use the retrieved
chunks and the conversation, and it must say when the chunks do not contain
the answer.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite the latest user question into one standalone search query. "
            "Use the conversation only to resolve words like 'it', 'them', or 'that policy'. "
            "Do not answer the question. Return only the rewritten question. "
            "If it is already standalone, return it unchanged.",
        ),
        (
            "human",
            "Conversation:\n{history}\n\nLatest question:\n{question}",
        ),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a personal knowledge assistant. Answer the user's question using "
            "only the document context below.\n"
            "Rules:\n"
            "- If the context does not contain the answer, say exactly: "
            "\"I could not find this information in the uploaded documents.\"\n"
            "- Do not use outside knowledge and do not guess.\n"
            "- When you use a fact, mention the source filename and the page number "
            "when a page number is shown.\n"
            "- Use the conversation only to understand follow-up questions, not as a "
            "source of facts.\n"
            "- Keep the answer clear and concise.",
        ),
        (
            "human",
            "Document context:\n{context}\n\n"
            "Conversation:\n{history}\n\n"
            "Question:\n{question}",
        ),
    ]
)


def format_context(chunks: list[dict]) -> str:
    """Turn retrieved chunks into the context block inserted into the prompt."""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") or {}
        source = metadata.get("source", "unknown")
        page = metadata.get("page")
        location = f"{source}, page {page}" if isinstance(page, int) else str(source)
        blocks.append(f"[{index}] {location}\n{chunk.get('page_content', '')}")
    return "\n\n".join(blocks)
