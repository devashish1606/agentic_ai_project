"""
Graph nodes for the LangGraph Customer Support Agent.

Supports two execution backends via `config["configurable"]["use_mock"]` (default True when
OPENAI_API_KEY is absent):
  - Deterministic Mock Mode: Zero network calls, deterministic routing & reflection tests.
  - Live LLM Mode: Uses `langchain_openai.ChatOpenAI` for triage, drafting, and quality critique.
"""

from __future__ import annotations

import json
import os
from typing import Any

from _compat import AIMessage, Command, SystemMessage, interrupt
from state import SupportAgentState, TicketCategory, TicketSeverity

# Embedded knowledge base articles (stand-in for Module 07 Qdrant retriever)
COMPANY_KB: list[dict[str, Any]] = [
    {
        "id": "KB-ACC-01",
        "category": "account",
        "keywords": ["2fa", "mfa", "authenticator", "password", "login", "lockout"],
        "title": "Two-Factor Authentication (2FA) & Account Recovery",
        "content": (
            "Users can reset 2FA from Settings -> Security -> Reset Authenticator using a backup "
            "recovery code. If backup codes are lost, identity verification completes within 4 hours."
        ),
    },
    {
        "id": "KB-BIL-02",
        "category": "billing",
        "keywords": ["invoice", "charge", "refund", "double", "billing", "card", "duplicate"],
        "title": "Duplicate Charges & Refund SLA Policy",
        "content": (
            "Duplicate card authorizations settle or auto-reverse within 24 hours. Confirmed duplicate "
            "charges receive a full refund within 3-5 business days via the original payment method."
        ),
    },
    {
        "id": "KB-TEC-03",
        "category": "technical",
        "keywords": ["502", "timeout", "api", "rate limit", "429", "webhook", "sdk"],
        "title": "API Rate Limits & Webhook Retry Diagnostics",
        "content": (
            "HTTP 429 indicates token-bucket throttling (default 120 req/min). Clients should honor "
            "Retry-After headers with exponential backoff and verify webhook HMAC-SHA256 signatures."
        ),
    },
    {
        "id": "KB-SEC-04",
        "category": "account",
        "keywords": ["breach", "unauthorized", "hacked", "wire", "fraud", "compromised"],
        "title": "Critical Security Incident Escalation Protocol",
        "content": (
            "All suspected account compromises or unauthorized financial transfers must immediately "
            "freeze active API tokens and escalate to Trust & Safety Tier-2 human review."
        ),
    },
]


def _should_use_mock(config: dict[str, Any] | None = None) -> bool:
    cfg = (config or {}).get("configurable", {})
    if "use_mock" in cfg:
        return bool(cfg["use_mock"])
    return not bool(os.getenv("OPENAI_API_KEY"))


def _get_live_llm():
    from langchain_openai import ChatOpenAI

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0.0, timeout=30.0)


def triage_node(state: SupportAgentState, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify ticket category and severity."""
    query = state.get("customer_query") or ""
    if not query and state.get("messages"):
        query = str(state["messages"][-1].content)
    q_lower = query.lower()

    if _should_use_mock(config):
        category: TicketCategory = "unknown"
        severity: TicketSeverity = "medium"

        if any(w in q_lower for w in ("breach", "unauthorized", "hacked", "compromised", "wire")):
            category = "account"
            severity = "critical"
        elif any(w in q_lower for w in ("invoice", "refund", "charge", "billing", "duplicate")):
            category = "billing"
            severity = "high" if "double" in q_lower or "duplicate" in q_lower else "medium"
        elif any(w in q_lower for w in ("2fa", "mfa", "password", "login")):
            category = "account"
            severity = "medium"
        elif any(w in q_lower for w in ("api", "429", "502", "timeout", "webhook")):
            category = "technical"
            severity = "medium"

        return {
            "customer_query": query,
            "category": category,
            "severity": severity,
            "revision_count": state.get("revision_count", 0),
            "max_revisions": state.get("max_revisions", 3),
            "step_count": 1,
            "audit_trail": [f"triage -> category={category}, severity={severity}"],
        }

    llm = _get_live_llm()
    prompt = (
        "Classify the customer support ticket into JSON with keys "
        '`category` ("billing"|"technical"|"account"|"unknown") and '
        '`severity` ("low"|"medium"|"high"|"critical"). Return JSON only.'
    )
    resp = llm.invoke([SystemMessage(content=prompt), ("human", query)])
    parsed = json.loads(str(resp.content))
    return {
        "customer_query": query,
        "category": parsed.get("category", "unknown"),
        "severity": parsed.get("severity", "medium"),
        "revision_count": state.get("revision_count", 0),
        "max_revisions": state.get("max_revisions", 3),
        "step_count": 1,
        "audit_trail": [f"triage(live) -> {parsed}"],
    }


def knowledge_lookup_node(
    state: SupportAgentState, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Retrieve matching internal KB articles for the customer query and category."""
    query = state.get("customer_query", "").lower()
    category = state.get("category", "unknown")

    scored: list[tuple[int, dict[str, Any]]] = []
    for article in COMPANY_KB:
        score = sum(2 for kw in article["keywords"] if kw in query)
        if article["category"] == category:
            score += 1
        if score > 0:
            scored.append((score, article))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_articles = [item[1] for item in scored[:2]]
    if not top_articles:
        top_articles = [COMPANY_KB[0]]

    doc_ids = [a["id"] for a in top_articles]
    snippets = [f"[{a['id']}] {a['title']}: {a['content']}" for a in top_articles]

    return {
        "kb_doc_ids": doc_ids,
        "kb_snippets": snippets,
        "step_count": 1,
        "audit_trail": [f"knowledge_lookup -> matched={doc_ids}"],
    }


def draft_response_node(
    state: SupportAgentState, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Generate or revise a customer-facing support response grounded in KB snippets."""
    query = state.get("customer_query", "")
    snippets = state.get("kb_snippets", [])
    feedback = state.get("critic_feedback", "")
    rev = state.get("revision_count", 0)
    kb_context = "\n".join(snippets) if snippets else "No KB articles found."

    if _should_use_mock(config):
        # On revision 0 for billing/duplicate queries, intentionally produce a vague first draft
        # lacking the refund SLA unless critic feedback is already supplied (e.g. via time-travel fork).
        if "duplicate" in query.lower() and rev == 0 and not feedback:
            draft = (
                f"Hello! We see your billing question regarding '{query}'. "
                "Please monitor your statement and reach out again if the charge remains."
            )
        else:
            feedback_note = f" Addressing review note: {feedback}" if feedback else ""
            draft = (
                f"Hello! Thank you for reaching out about '{query}'. "
                f"Based on our policy ({', '.join(state.get('kb_doc_ids', []))}): "
                f"{kb_context}{feedback_note}"
            )

        return {
            "draft_response": draft,
            "messages": [AIMessage(content=f"[Draft v{rev + 1}] {draft}", name="draft_response")],
            "step_count": 1,
            "audit_trail": [f"draft_response -> v{rev + 1}"],
        }

    llm = _get_live_llm()
    sys_msg = (
        "You are a concise, empathetic customer support engineer. Ground your response strictly "
        "in the provided KB snippets. If critic feedback is given, fix every flaw it identifies."
    )
    user_msg = (
        f"Customer Query: {query}\n"
        f"KB Evidence:\n{kb_context}\n"
        f"Prior Critic Feedback: {feedback or 'None'}"
    )
    resp = llm.invoke([SystemMessage(content=sys_msg), ("human", user_msg)])
    draft = str(resp.content)
    return {
        "draft_response": draft,
        "messages": [AIMessage(content=f"[Draft v{rev + 1}] {draft}", name="draft_response")],
        "step_count": 1,
        "audit_trail": [f"draft_response(live) -> v{rev + 1}"],
    }


def quality_critic_node(
    state: SupportAgentState, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Score the draft response (0-10) and provide structured revision feedback if needed."""
    query = state.get("customer_query", "")
    draft = state.get("draft_response", "")
    rev = state.get("revision_count", 0)

    if _should_use_mock(config):
        if "[force_low_score]" in query.lower():
            score = 4
            feedback = "Forced quality failure for loop-guard verification."
        elif "3-5 business days" not in draft and "duplicate" in query.lower() and rev == 0:
            score = 5
            feedback = "Missing explicit 3-5 business day refund SLA and KB policy citation."
        else:
            score = 9
            feedback = "Draft is accurate, polite, and grounded in KB evidence."

        next_rev = rev + 1 if score < 8 else rev
        return {
            "critic_score": score,
            "critic_feedback": feedback,
            "revision_count": next_rev,
            "step_count": 1,
            "audit_trail": [f"quality_critic -> score={score}, rev={next_rev}"],
        }

    llm = _get_live_llm()
    prompt = (
        "Score this support draft from 0 to 10 for accuracy, KB grounding, and clarity. "
        'Return JSON only: {"score": int, "feedback": str}.'
    )
    resp = llm.invoke([
        SystemMessage(content=prompt),
        ("human", f"Query: {query}\nDraft: {draft}"),
    ])
    parsed = json.loads(str(resp.content))
    score = int(parsed.get("score", 7))
    feedback = str(parsed.get("feedback", ""))
    next_rev = rev + 1 if score < 8 else rev
    return {
        "critic_score": score,
        "critic_feedback": feedback,
        "revision_count": next_rev,
        "step_count": 1,
        "audit_trail": [f"quality_critic(live) -> score={score}, rev={next_rev}"],
    }


def human_escalation_node(
    state: SupportAgentState, config: dict[str, Any] | None = None
) -> Command:
    """Pause execution via interrupt() for human-in-the-loop review and route on resume."""
    payload = {
        "ticket_id": state.get("ticket_id", "unknown"),
        "severity": state.get("severity", "unknown"),
        "category": state.get("category", "unknown"),
        "customer_query": state.get("customer_query", ""),
        "draft_response": state.get("draft_response", ""),
        "critic_score": state.get("critic_score", 0),
        "reason": (
            "Critical severity requires human authorization"
            if state.get("severity") == "critical"
            else "Exceeded max automated revision cycles"
        ),
    }

    # Execution pauses here and persists checkpoint; on Command(resume=...),
    # the node re-enters and interrupt() returns the human's decision payload.
    decision = interrupt(payload)
    if not isinstance(decision, dict):
        decision = {"action": str(decision), "reviewer": "human-operator"}

    action = str(decision.get("action", "approve")).lower()
    reviewer = str(decision.get("reviewer", "human-operator"))
    note = str(decision.get("note", ""))

    if action == "revise":
        return Command(
            update={
                "needs_human": False,
                "human_decision": decision,
                "critic_feedback": note or "Human reviewer requested another revision.",
                "step_count": 1,
                "audit_trail": [f"human_escalation -> action=revise by {reviewer}"],
            },
            goto="draft_response",
        )

    if action == "reject":
        return Command(
            update={
                "needs_human": True,
                "human_decision": decision,
                "final_response": (
                    f"Ticket {state.get('ticket_id')} has been escalated to Tier-2 Support "
                    f"by {reviewer}. {note}".strip()
                ),
                "resolution_status": "rejected",
                "step_count": 1,
                "audit_trail": [f"human_escalation -> action=reject by {reviewer}"],
            },
            goto="finalize",
        )

    # Default: approve (optionally using human-edited response)
    approved_draft = decision.get("edited_response") or state.get("draft_response") or (
        "Your critical security request has been verified and actioned by our Trust & Safety team."
    )
    return Command(
        update={
            "needs_human": False,
            "human_decision": decision,
            "draft_response": approved_draft,
            "resolution_status": "escalated",
            "step_count": 1,
            "audit_trail": [f"human_escalation -> action=approve by {reviewer}"],
        },
        goto="finalize",
    )


def finalize_node(state: SupportAgentState, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Produce final customer response and mark ticket resolution status."""
    if state.get("resolution_status") == "rejected":
        final_text = state.get("final_response", "Ticket escalated to Tier-2 Support.")
        status = "rejected"
    else:
        final_text = state.get("draft_response") or state.get("final_response") or "Resolved."
        status = state.get("resolution_status") or (
            "escalated" if state.get("human_decision") else "resolved"
        )

    return {
        "final_response": final_text,
        "resolution_status": status,
        "messages": [AIMessage(content=final_text, name="finalize")],
        "step_count": 1,
        "audit_trail": [f"finalize -> status={status}"],
    }
