"""Module 14 - Example 04: Agent As a Tool (Orchestrator-Workers) vs Handoffs (Peer-to-Peer).

Demonstrates:
1. Pattern A — agent.as_tool(tool_name, tool_description):
   An Orchestrator agent fans out isolated sub-queries to specialist agents
   (SecurityReviewer, CostEstimator), receives their outputs as tool strings,
   and synthesizes ONE unified final answer. `result.last_agent` stays Orchestrator.
2. Pattern B — handoffs=[...]:
   A Triage agent transfers control completely to BillingSpecialist or IncidentSpecialist.
   `result.last_agent` becomes the target specialist for subsequent conversation turns.
3. Shared RunContextWrapper[ArchitectureContext] propagated across sub-agents.

Usage:
    python3 04_agent_as_tool.py --dry-run
    OPENAI_API_KEY=sk-... python3 04_agent_as_tool.py
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass, field
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from agents import Agent, RunContextWrapper, Runner, function_tool, handoff, trace

    AGENTS_AVAILABLE = True
except ImportError:
    AGENTS_AVAILABLE = False
    Agent = Any  # type: ignore[misc, assignment]
    Runner = Any  # type: ignore[misc, assignment]

    class RunContextWrapper:  # type: ignore[no-redef]
        def __init__(self, context: Any) -> None:
            self.context = context

    def function_tool(fn: Any) -> Any:  # type: ignore[no-redef]
        return fn


@dataclass
class ArchitectureContext:
    """Shared context passed to Runner.run() and propagated to sub-agents/handoffs."""

    org_name: str
    monthly_budget_usd: float
    events: list[str] = field(default_factory=list)


async def _get_org_budget_policy_impl(ctx: RunContextWrapper[ArchitectureContext]) -> str:
    """Retrieve the organization's monthly cloud & AI budget policy."""
    ctx.context.events.append("get_org_budget_policy called")
    return f"Org={ctx.context.org_name}, MonthlyBudgetUSD={ctx.context.monthly_budget_usd:.2f}"


get_org_budget_policy = function_tool(_get_org_budget_policy_impl)


def build_orchestrator_workers_system(model: str) -> tuple[Any, dict[str, str]]:
    """Build Pattern A: Centralized Orchestrator using specialist agents via .as_tool()."""
    if not AGENTS_AVAILABLE:
        raise RuntimeError("openai-agents is not installed.")

    security_agent = Agent[ArchitectureContext](
        name="SecurityReviewer",
        instructions=(
            "You are an AppSec specialist. Given a proposed architecture, "
            "return top 3 security risks and concrete mitigations in <= 80 words."
        ),
        model=model,
    )

    finops_agent = Agent[ArchitectureContext](
        name="FinOpsEstimator",
        instructions=(
            "You are a FinOps specialist. Always check get_org_budget_policy first, "
            "then evaluate whether the proposed design fits the budget in <= 80 words."
        ),
        model=model,
        tools=[get_org_budget_policy],
    )

    orchestrator = Agent[ArchitectureContext](
        name="PrincipalOrchestrator",
        instructions=(
            "You are the Principal Architect. When evaluating a proposal, consult BOTH "
            "`consult_security_reviewer` and `consult_finops_estimator`, then synthesize "
            "one cohesive executive recommendation."
        ),
        model=model,
        tools=[
            security_agent.as_tool(
                tool_name="consult_security_reviewer",
                tool_description="Delegate a focused security risk analysis to the SecurityReviewer agent.",
            ),
            finops_agent.as_tool(
                tool_name="consult_finops_estimator",
                tool_description="Delegate cloud/AI budget compliance review to the FinOpsEstimator agent.",
            ),
        ],
    )
    meta = {
        "pattern": "Orchestrator-Workers (agent.as_tool)",
        "expected_last_agent": "PrincipalOrchestrator",
        "context_isolation": "Each worker sees ONLY the sub-query string passed by Orchestrator.",
    }
    return orchestrator, meta


def build_peer_handoff_system(model: str) -> tuple[Any, dict[str, str]]:
    """Build Pattern B: Decentralized Peer-to-Peer Triage using handoffs=[...]."""
    if not AGENTS_AVAILABLE:
        raise RuntimeError("openai-agents is not installed.")

    billing_specialist = Agent[ArchitectureContext](
        name="BillingSpecialist",
        instructions="Resolve invoice, seat pricing, and budget cap questions directly with the user.",
        model=model,
        tools=[get_org_budget_policy],
    )

    incident_specialist = Agent[ArchitectureContext](
        name="IncidentSpecialist",
        instructions="Triage production outages, error spikes, and rollback checklists directly with the user.",
        model=model,
    )

    triage_agent = Agent[ArchitectureContext](
        name="FrontlineTriage",
        instructions=(
            "Classify the user's request and immediately hand off to either "
            "BillingSpecialist or IncidentSpecialist. Do not answer specialist questions yourself."
        ),
        model=model,
        handoffs=[
            handoff(
                agent=billing_specialist,
                on_handoff=lambda ctx: ctx.context.events.append("handoff->BillingSpecialist"),
            ),
            handoff(
                agent=incident_specialist,
                on_handoff=lambda ctx: ctx.context.events.append("handoff->IncidentSpecialist"),
            ),
        ],
    )
    meta = {
        "pattern": "Peer-to-Peer Control Transfer (handoffs)",
        "expected_last_agent": "BillingSpecialist or IncidentSpecialist",
        "context_isolation": "Target specialist inherits full conversation history.",
    }
    return triage_agent, meta


async def run_live() -> None:
    """Execute both patterns live and compare result.last_agent and trace events."""
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    ctx_a = ArchitectureContext(org_name="Acme-AI", monthly_budget_usd=2500.0)
    ctx_b = ArchitectureContext(org_name="Acme-AI", monthly_budget_usd=2500.0)

    orchestrator, _ = build_orchestrator_workers_system(model)
    triage, _ = build_peer_handoff_system(model)

    with trace("Module14-OrchestratorVsHandoffs"):
        print("--- Pattern A: agent.as_tool() ---")
        res_a = await Runner.run(
            orchestrator,
            "Evaluate mounting 5 community MCP servers with full filesystem access on 8x A100 GPUs.",
            context=ctx_a,
            max_turns=8,
        )
        print(f"last_agent : {res_a.last_agent.name}")
        print(f"events     : {ctx_a.events}")
        print(f"final_output:\n{res_a.final_output}\n")

        print("--- Pattern B: handoffs=[...] ---")
        res_b = await Runner.run(
            triage,
            "Can you check whether our monthly budget policy covers another $400 GPU node?",
            context=ctx_b,
            max_turns=6,
        )
        print(f"last_agent : {res_b.last_agent.name}")
        print(f"events     : {ctx_b.events}")
        print(f"final_output:\n{res_b.final_output}\n")


def run_dry_run() -> None:
    """Compare Orchestrator-Workers vs Handoffs structurally without API calls."""
    print("=" * 72)
    print("DRY-RUN MODE: agent.as_tool() vs handoffs=[...]")
    print("=" * 72)

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    if AGENTS_AVAILABLE:
        orchestrator, meta_a = build_orchestrator_workers_system(model)
        triage, meta_b = build_peer_handoff_system(model)
        print(f"Pattern A: {meta_a['pattern']}")
        print(f"  Tools on {orchestrator.name}: {[t.name for t in orchestrator.tools]}")
        print(f"  expected last_agent : {meta_a['expected_last_agent']}")
        print(f"  context isolation   : {meta_a['context_isolation']}\n")

        print(f"Pattern B: {meta_b['pattern']}")
        print(f"  Handoffs on {triage.name}: {[h.agent_name for h in triage.handoffs]}")
        print(f"  expected last_agent : {meta_b['expected_last_agent']}")
        print(f"  context isolation   : {meta_b['context_isolation']}\n")
    else:
        print("Pattern A: Orchestrator-Workers via agent.as_tool()")
        print("  - Parent stays in charge (last_agent == PrincipalOrchestrator)")
        print("  - Sub-agents run in isolated mini-loops and return strings to parent")
        print("  - Supports parallel worker fan-out; keep graph acyclic to prevent O(b^d) recursion!\n")
        print("Pattern B: Peer-to-Peer via handoffs=[...]")
        print("  - Triage transfers control completely (last_agent == BillingSpecialist)")
        print("  - Specialist inherits conversation history and owns subsequent user turns")
        print("  - Bounded by single outer Runner.run(..., max_turns=N) budget\n")

    # Verify RunContextWrapper propagation in dry-run
    ctx = ArchitectureContext(org_name="Acme-AI", monthly_budget_usd=2500.0)
    policy = asyncio.run(_get_org_budget_policy_impl(RunContextWrapper(ctx)))
    print(f"Verified shared RunContextWrapper policy check: {policy}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI Agents SDK Orchestrator vs Handoffs demo.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect topologies without API calls.")
    args = parser.parse_args()

    if args.dry_run or not AGENTS_AVAILABLE or not os.getenv("OPENAI_API_KEY"):
        if not args.dry_run:
            print(
                "[INFO] Running --dry-run (requires 'openai-agents' and OPENAI_API_KEY for live run).",
                file=sys.stderr,
            )
        run_dry_run()
        return 0

    asyncio.run(run_live())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
