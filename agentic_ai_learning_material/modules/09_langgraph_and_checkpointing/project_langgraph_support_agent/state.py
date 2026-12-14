"""State schema and custom reducers for the LangGraph Customer Support Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from _compat import AnyMessage, add_messages


def merge_unique_strings(existing: list[str], incoming: list[str]) -> list[str]:
    """Reducer that merges string lists without duplicates while preserving order."""
    seen = set(existing)
    merged = list(existing)
    for item in incoming:
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def append_audit_trail(existing: list[str], incoming: list[str]) -> list[str]:
    """Bounded audit-log reducer retaining the latest 50 trace entries."""
    combined = list(existing) + list(incoming)
    return combined[-50:]


TicketCategory = Literal["billing", "technical", "account", "unknown"]
TicketSeverity = Literal["low", "medium", "high", "critical"]


class SupportAgentState(TypedDict, total=False):
    """Shared Pregel state passed across every node in the Support Agent graph."""

    # Conversation & reasoning transcript managed by LangGraph's ID-aware add_messages reducer
    messages: Annotated[list[AnyMessage], add_messages]

    # Ticket metadata
    ticket_id: str
    customer_query: str
    category: TicketCategory
    severity: TicketSeverity

    # Retrieved Knowledge Base evidence (unique IDs + text snippets)
    kb_doc_ids: Annotated[list[str], merge_unique_strings]
    kb_snippets: list[str]

    # Drafting & reflection state
    draft_response: str
    critic_score: int
    critic_feedback: str
    revision_count: int
    max_revisions: int

    # Monotonic superstep/node execution counter (safe under parallel updates)
    step_count: Annotated[int, operator.add]
    audit_trail: Annotated[list[str], append_audit_trail]

    # Human-in-the-loop escalation & final outcome
    needs_human: bool
    human_decision: Optional[dict[str, str]]
    final_response: str
    resolution_status: Literal["resolved", "escalated", "rejected", "pending"]
