"""
Compiled LangGraph StateGraph for the Customer Support Agent.

Topology:
    START -> triage
      triage --(critical)--> human_escalation (HITL interrupt)
      triage --(standard)--> knowledge_lookup -> draft_response -> quality_critic
      quality_critic --(score >= 8)--> finalize -> END
      quality_critic --(revision_count >= max_revisions)--> human_escalation (loop guard!)
      quality_critic --(score < 8 & under max_revisions)--> draft_response (reflection cycle)
      human_escalation --(Command resume)--> finalize | draft_response
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

from _compat import END, START, StateGraph
from nodes import (
    draft_response_node,
    finalize_node,
    human_escalation_node,
    knowledge_lookup_node,
    quality_critic_node,
    triage_node,
)
from state import SupportAgentState


def route_after_triage(state: SupportAgentState) -> Literal["escalate", "lookup"]:
    """Route critical tickets directly to human review; all others go to KB lookup."""
    if state.get("severity") == "critical":
        return "escalate"
    return "lookup"


def route_after_critic(state: SupportAgentState) -> Literal["approve", "revise", "escalate"]:
    """
    Evaluate draft quality with priority-ordered loop-breaker guardrails.

    Order matters:
      1. Approve if critic_score >= 8.
      2. Break cycle to human_escalation if revision_count >= max_revisions.
      3. Otherwise loop back to draft_response for another revision.
    """
    score = state.get("critic_score", 0)
    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 3)

    if score >= 8:
        return "approve"
    if revisions >= max_revisions:
        return "escalate"
    return "revise"


def build_support_graph(
    checkpointer: Any = None,
    interrupt_before: Optional[Sequence[str]] = None,
):
    """Build and compile the stateful Customer Support Agent graph."""
    builder = StateGraph(SupportAgentState)

    builder.add_node("triage", triage_node)
    builder.add_node("knowledge_lookup", knowledge_lookup_node)
    builder.add_node("draft_response", draft_response_node)
    builder.add_node("quality_critic", quality_critic_node)
    builder.add_node("human_escalation", human_escalation_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "triage")

    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {
            "escalate": "human_escalation",
            "lookup": "knowledge_lookup",
        },
    )

    builder.add_edge("knowledge_lookup", "draft_response")
    builder.add_edge("draft_response", "quality_critic")

    builder.add_conditional_edges(
        "quality_critic",
        route_after_critic,
        {
            "approve": "finalize",
            "revise": "draft_response",
            "escalate": "human_escalation",
        },
    )

    builder.add_edge("finalize", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=list(interrupt_before) if interrupt_before else None,
    )


def export_mermaid_diagram(graph: Any = None) -> str:
    """Return the Mermaid flowchart representation of the compiled support graph."""
    target = graph or build_support_graph()
    return target.get_graph().draw_mermaid()
