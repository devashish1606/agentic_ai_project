"""Small helpers shared by the workflow and the Streamlit interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.utils.exceptions import UnsupportedDocumentError

MISSING_API_KEY_MESSAGE = "No API key yet. Add it in .env and restart."
INVALID_API_KEY_MESSAGE = "That API key was rejected. Check .env and restart."
TIMEOUT_MESSAGE = "The request timed out. Check your connection and try again."
NETWORK_MESSAGE = "Couldn't reach OpenAI. Check your connection."
RATE_LIMIT_MESSAGE = "Too many requests. Wait a moment and try again."
GENERIC_API_MESSAGE = "The request failed. Try again in a moment."
NO_DOCUMENTS_MESSAGE = "Add a pdf or txt first."
NOT_FOUND_MESSAGE = "I couldn't find that in your files."
GREETING_MESSAGE = "Hey. Ask me something from the files you've added."
VECTOR_STORE_UNAVAILABLE_MESSAGE = "Couldn't open the saved files."
PLACEHOLDER_API_KEY = "your_api_key_here"
ALLOWED_SUFFIXES = {".pdf", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank you",
    "good morning",
    "good afternoon",
    "good evening",
}


def api_key_is_configured(api_key: str | None) -> bool:
    """Return True when the key is present and is not the example placeholder."""
    if api_key is None:
        return False
    cleaned = api_key.strip()
    return bool(cleaned) and cleaned != PLACEHOLDER_API_KEY


def safe_filename(name: str) -> str:
    """Keep only the file name and allow PDF or TXT uploads."""
    cleaned = Path(name).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise UnsupportedDocumentError("The file name is not valid.")
    if Path(cleaned).suffix.lower() not in ALLOWED_SUFFIXES:
        raise UnsupportedDocumentError("Only PDF and TXT files are supported.")
    return cleaned


def is_greeting(text: str) -> bool:
    """Detect a standalone greeting so the graph can skip document search."""
    normalized = " ".join(text.strip().lower().strip("!?. ,").split())
    return normalized in _GREETINGS


def message_text(response: Any) -> str:
    """Read plain text from a chat-model response."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def format_history(messages: list[Any], limit: int = 8) -> str:
    """Format earlier turns, leaving the latest user question out.

    The latest human message is passed separately as the question. Keeping
    only the last few turns stops a long chat from filling the prompt.
    """
    prior = list(messages)
    if prior and getattr(prior[-1], "type", "") == "human":
        prior = prior[:-1]
    lines: list[str] = []
    for message in prior[-limit:]:
        role = "User" if getattr(message, "type", "") == "human" else "Assistant"
        lines.append(f"{role}: {getattr(message, 'content', '')}")
    return "\n".join(lines)


def document_to_dict(document: Any) -> dict[str, Any]:
    """Convert a LangChain Document into data the checkpointer can store."""
    metadata: dict[str, Any] = {}
    for key, value in dict(getattr(document, "metadata", {})).items():
        if isinstance(value, (str, int, float, bool)):
            metadata[key] = value
    return {
        "page_content": getattr(document, "page_content", ""),
        "metadata": metadata,
    }


def sources_from_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the source list shown under an answer."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None, str]] = set()
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        source = str(metadata.get("source", "unknown"))
        page = metadata.get("page")
        page_number = page if isinstance(page, int) else None
        chunk_id = str(metadata.get("chunk_id", ""))
        key = (source, page_number, chunk_id)
        if key in seen:
            continue
        seen.add(key)
        snippet = " ".join(str(chunk.get("page_content", "")).split())
        if len(snippet) > 180:
            snippet = snippet[:177] + "..."
        item: dict[str, Any] = {
            "source": source,
            "chunk_id": chunk_id,
            "snippet": snippet,
        }
        if page_number is not None:
            item["page"] = page_number
        sources.append(item)
    return sources


def format_source_label(source: dict[str, Any]) -> str:
    """Return a readable source label such as ``handbook.pdf (page 2)``."""
    name = str(source.get("source", "unknown"))
    page = source.get("page")
    if isinstance(page, int):
        return f"{name} (page {page})"
    return name


def display_path(path: Path, root: Path) -> str:
    """Show a project-relative path when the file lives inside the project."""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def public_api_error(exc: Exception) -> str:
    """Map an API exception to a message that does not reveal secrets."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = _message_for(current)
        if message is not None:
            return message
        current = current.__cause__ or current.__context__
    return GENERIC_API_MESSAGE


def _message_for(exc: BaseException) -> str | None:
    name = exc.__class__.__name__.lower()
    text = str(exc).lower()
    if (
        "authentication" in name
        or "permissiondenied" in name
        or "invalid_api_key" in text
        or "incorrect api key" in text
    ):
        return INVALID_API_KEY_MESSAGE
    if "timeout" in name or "timed out" in text:
        return TIMEOUT_MESSAGE
    if "connection" in name or "connecterror" in name or "network" in text:
        return NETWORK_MESSAGE
    if "ratelimit" in name or "rate limit" in text:
        return RATE_LIMIT_MESSAGE
    if name in {"embeddingerror", "llmserviceerror", "apperror"}:
        return str(exc)
    return None
