"""
Runnable verification suite for the LangGraph Customer Support Agent.

Usage:
    python3 test_graph.py --mock   # Standalone deterministic run (no API key or Docker required)
    python3 test_graph.py --live   # Live OpenAI + MongoDB (falls back to InMemorySaver if Mongo down)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure local project imports resolve regardless of caller working directory
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from _compat import Command, HumanMessage, USING_REAL_LANGGRAPH
from checkpointer import create_checkpointer
from graph import build_support_graph, export_mermaid_diagram


def _make_config(thread_id: str, use_mock: bool) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "use_mock": use_mock,
        },
        "recursion_limit": 25,
    }


def run_all_tests(use_mock: bool = True, force_memory: bool = False) -> None:
    runtime_label = "real langgraph" if USING_REAL_LANGGRAPH else "standalone _compat runtime"
    print(f"=== LangGraph Support Agent Verification ({runtime_label}, mock={use_mock}) ===\n")

    with create_checkpointer(force_memory=force_memory) as (checkpointer, backend):
        print(f"[Checkpointer] Active backend: {backend}")
        graph = build_support_graph(checkpointer=checkpointer)

        # ------------------------------------------------------------------
        # Test 1: Standard Routing & Happy Path
        # ------------------------------------------------------------------
        cfg_1 = _make_config("test-happy-001", use_mock)
        res_1 = graph.invoke(
            {
                "ticket_id": "TKT-101",
                "messages": [HumanMessage(content="How do I reset my 2FA authenticator?")],
            },
            config=cfg_1,
        )
        assert res_1["category"] == "account", f"Expected account, got {res_1.get('category')}"
        assert res_1["severity"] == "medium", f"Expected medium, got {res_1.get('severity')}"
        assert "KB-ACC-01" in res_1["kb_doc_ids"], f"Expected KB-ACC-01 in {res_1.get('kb_doc_ids')}"
        assert res_1["resolution_status"] == "resolved"
        assert res_1["step_count"] >= 5
        if use_mock:
            assert res_1["revision_count"] == 0
            assert res_1["critic_score"] >= 8
        print("[PASS] Test 1: Standard Routing & Happy Path")

        # ------------------------------------------------------------------
        # Test 2: Reflection Cycle (Draft v1 -> Critic Reject -> Draft v2 -> Pass)
        # ------------------------------------------------------------------
        cfg_2 = _make_config("test-reflection-002", use_mock)
        res_2 = graph.invoke(
            {
                "ticket_id": "TKT-102",
                "messages": [HumanMessage(content="I was charged a duplicate invoice on my card!")],
            },
            config=cfg_2,
        )
        assert res_2["category"] == "billing"
        assert res_2["resolution_status"] == "resolved"
        if use_mock:
            assert res_2["revision_count"] == 1, f"Expected 1 revision, got {res_2.get('revision_count')}"
            assert res_2["critic_score"] >= 8
            assert "3-5 business days" in res_2["final_response"]
        print("[PASS] Test 2: Reflection Cycle (Draft -> Critic -> Revise -> Approve)")

        # ------------------------------------------------------------------
        # Test 3: Loop-Breaker Guardrail (breaks cycle to human_escalation)
        # ------------------------------------------------------------------
        if use_mock:
            cfg_3 = _make_config("test-loopguard-003", use_mock)
            paused_3 = graph.invoke(
                {
                    "ticket_id": "TKT-103",
                    "max_revisions": 2,
                    "messages": [
                        HumanMessage(content="[FORCE_LOW_SCORE] My API returns 429 rate limit errors")
                    ],
                },
                config=cfg_3,
            )
            assert "__interrupt__" in paused_3, "Loop guard should pause at human_escalation"
            assert paused_3["revision_count"] == 2
            resumed_3 = graph.invoke(
                Command(
                    resume={
                        "action": "approve",
                        "reviewer": "oncall-sre",
                        "edited_response": "Please honor Retry-After headers with exponential backoff.",
                    }
                ),
                config=cfg_3,
            )
            assert resumed_3["resolution_status"] == "escalated"
            assert "Retry-After" in resumed_3["final_response"]
            print("[PASS] Test 3: Loop-Breaker Guardrail -> Human Escalation & Resume")
        else:
            print("[SKIP] Test 3: Loop-Breaker deterministic trigger only runs in --mock mode")

        # ------------------------------------------------------------------
        # Test 4: Checkpointing & HITL Interrupt / Command(resume=...)
        # ------------------------------------------------------------------
        cfg_4 = _make_config("test-hitl-critical-004", use_mock)
        paused_4 = graph.invoke(
            {
                "ticket_id": "TKT-911",
                "messages": [
                    HumanMessage(content="URGENT: Unauthorized wire transfer and account breach!")
                ],
            },
            config=cfg_4,
        )
        assert "__interrupt__" in paused_4, "Critical ticket must trigger HITL interrupt"
        snap_4 = graph.get_state(cfg_4)
        assert "human_escalation" in snap_4.next, f"Expected waiting at human_escalation, got {snap_4.next}"

        resumed_4 = graph.invoke(
            Command(
                resume={
                    "action": "approve",
                    "reviewer": "sec-lead-alice",
                    "note": "Tokens rotated and wire blocked.",
                }
            ),
            config=cfg_4,
        )
        assert resumed_4["resolution_status"] == "escalated"
        assert resumed_4["human_decision"]["reviewer"] == "sec-lead-alice"
        print("[PASS] Test 4: Checkpointing & HITL interrupt() / Command(resume=...)")

        # ------------------------------------------------------------------
        # Test 5: Time-Travel Replay & update_state() State Forking
        # ------------------------------------------------------------------
        if use_mock:
            history = list(graph.get_state_history(cfg_2))
            assert len(history) >= 4, f"Expected >= 4 snapshots in history, got {len(history)}"

            # Locate the checkpoint right after knowledge_lookup (next == ('draft_response',))
            # and before any revision occurred (revision_count == 0).
            fork_base = None
            for snap in history:
                if snap.next == ("draft_response",) and snap.values.get("revision_count", 0) == 0:
                    fork_base = snap
            assert fork_base is not None, "Could not locate pre-draft checkpoint for time-travel fork"

            forked_cfg = graph.update_state(
                fork_base.config,
                values={"critic_feedback": "VIP SLA: Emphasize 24-hour priority refund guarantee."},
                as_node="knowledge_lookup",
            )
            forked_res = graph.invoke(None, config=forked_cfg)
            assert "VIP SLA: Emphasize 24-hour priority refund guarantee." in forked_res["final_response"]
            assert forked_res["revision_count"] == 0, "Injected guidance should pass on first draft!"
            print("[PASS] Test 5: Time-Travel History & update_state() State Forking")
        else:
            print("[SKIP] Test 5: Time-Travel deterministic fork assertion only runs in --mock mode")

        # ------------------------------------------------------------------
        # Test 6: Mermaid Diagram Export & Streaming Updates
        # ------------------------------------------------------------------
        mermaid = export_mermaid_diagram(graph)
        for expected_node in ("triage", "knowledge_lookup", "draft_response", "quality_critic", "finalize"):
            assert expected_node in mermaid, f"Missing {expected_node} in Mermaid output"

        streamed_nodes = []
        for chunk in graph.stream(
            {
                "ticket_id": "TKT-106",
                "messages": [HumanMessage(content="API webhook returns 502 timeout")],
            },
            config=_make_config("test-stream-006", use_mock),
            stream_mode="updates",
        ):
            streamed_nodes.extend(chunk.keys())
        assert "triage" in streamed_nodes and "finalize" in streamed_nodes
        print("[PASS] Test 6: Mermaid Graph Export & Streaming Updates")

    print("\nALL TESTS PASSED SUCCESSFULLY.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the LangGraph Support Agent workflow.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", help="Run with deterministic mock LLM logic.")
    mode_group.add_argument("--live", action="store_true", help="Run with live ChatOpenAI (requires OPENAI_API_KEY).")
    parser.add_argument(
        "--force-memory",
        action="store_true",
        help="Force InMemorySaver instead of probing MongoDB.",
    )
    args = parser.parse_args()

    use_mock = not args.live
    run_all_tests(use_mock=use_mock, force_memory=args.force_memory)


if __name__ == "__main__":
    main()
