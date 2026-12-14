"""Module 14 - Example 03: Function Tools, RunContextWrapper DI, Error Redaction & Dynamic Gating.

Demonstrates:
1. @function_tool automatic schema generation from type hints + Google docstrings.
2. RunContextWrapper[AppContext] injecting tenant_id, user_role, and secrets
   without ever exposing them in the LLM-visible JSON Schema.
3. Custom failure_error_function that scrubs internal infrastructure errors before
   returning recovery guidance to the LLM.
4. Dynamic is_enabled predicate for turn-by-turn RBAC tool gating.

Usage:
    python3 03_function_tools.py --dry-run
    OPENAI_API_KEY=sk-... python3 03_function_tools.py
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from agents import Agent, RunContextWrapper, Runner, function_tool

    AGENTS_AVAILABLE = True
except ImportError:
    AGENTS_AVAILABLE = False
    Agent = Any  # type: ignore[misc, assignment]
    Runner = Any  # type: ignore[misc, assignment]

    class RunContextWrapper:  # type: ignore[no-redef]
        """Lightweight fallback wrapper for dry-run inspection when agents is absent."""

        def __init__(self, context: Any) -> None:
            self.context = context

    def function_tool(*dargs: Any, **dkwargs: Any) -> Any:  # type: ignore[no-redef]
        """Fallback no-op decorator preserving metadata for dry-run tests."""
        def decorator(fn: Any) -> Any:
            fn._tool_meta = dkwargs
            return fn
        return decorator(dargs[0]) if dargs and callable(dargs[0]) else decorator


@dataclass
class AppContext:
    """Private runtime dependencies injected by Runner—NEVER serialized to the LLM."""

    tenant_id: str
    user_role: Literal["viewer", "admin"]
    internal_db_dsn: str
    audit_log: list[str] = field(default_factory=list)


def sanitize_tool_error(ctx: RunContextWrapper[AppContext], error: Exception) -> str:
    """Custom failure_error_function: logs internal details, returns safe hint to LLM."""
    # Log full internal diagnostics safely (never expose DSNs/tokens to model!)
    ctx.context.audit_log.append(f"ERROR[{type(error).__name__}]: {error}")
    if isinstance(error, ValueError):
        return f"Invalid tool input: {error}. Adjust parameters and retry."
    return (
        "Internal service dependency is temporarily unavailable. "
        "Do not guess internal identifiers; inform the user politely."
    )


def is_admin_user(ctx: RunContextWrapper[AppContext], agent: Any) -> bool:
    """Dynamic is_enabled predicate hiding destructive tools from non-admin users."""
    return ctx.context.user_role == "admin"


async def _lookup_order_impl(
    ctx: RunContextWrapper[AppContext],
    order_id: str,
) -> str:
    """Look up an order status strictly scoped to the authenticated tenant.

    Args:
        order_id: Public order identifier formatted like 'ORD-1001'.
    """
    if not order_id.startswith("ORD-"):
        raise ValueError("order_id must start with 'ORD-'")

    # Private secret & tenant isolation enforced in Python, not via LLM arguments
    ctx.context.audit_log.append(
        f"lookup_order tenant={ctx.context.tenant_id} order={order_id}"
    )
    fake_db = {
        ("acme-corp", "ORD-1001"): {"status": "shipped", "total_usd": 249.00},
        ("acme-corp", "ORD-1002"): {"status": "processing", "total_usd": 89.50},
    }
    record = fake_db.get((ctx.context.tenant_id, order_id))
    if record is None:
        return json.dumps({"found": False, "order_id": order_id})
    return json.dumps({"found": True, "order_id": order_id, **record})


async def _issue_refund_impl(
    ctx: RunContextWrapper[AppContext],
    order_id: str,
    reason: str,
) -> str:
    """Issue a full refund for an order (admin-only tool).

    Args:
        order_id: Public order identifier (e.g., 'ORD-1001').
        reason: Short business justification for the audit log.
    """
    if ctx.context.user_role != "admin":
        raise PermissionError("Unauthorized role attempted refund.")
    if order_id == "ORD-9999":
        # Simulate an internal DB error containing sensitive host/DSN info
        raise ConnectionError(f"Failed connecting to {ctx.context.internal_db_dsn}")

    ctx.context.audit_log.append(
        f"refund tenant={ctx.context.tenant_id} order={order_id} reason={reason!r}"
    )
    return json.dumps({"refunded": True, "order_id": order_id, "tenant": ctx.context.tenant_id})


lookup_order = function_tool(failure_error_function=sanitize_tool_error)(_lookup_order_impl)
issue_refund = function_tool(
    is_enabled=is_admin_user,
    failure_error_function=sanitize_tool_error,
)(_issue_refund_impl)


def build_support_agent() -> Any:
    """Create a Customer Support agent with RBAC-gated Function Tools."""
    if not AGENTS_AVAILABLE:
        raise RuntimeError("openai-agents is not installed.")
    return Agent[AppContext](
        name="TenantSupportAgent",
        instructions=(
            "Help users check order status and process refunds when authorized. "
            "Never ask users for tenant IDs or database credentials."
        ),
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        tools=[lookup_order, issue_refund],
    )


async def run_dry_run() -> None:
    """Verify RunContextWrapper isolation, is_enabled RBAC gating, and error redaction."""
    print("=" * 72)
    print("DRY-RUN MODE: Function Tools, RunContextWrapper & RBAC Gating")
    print("=" * 72)

    viewer_ctx = RunContextWrapper(
        AppContext(
            tenant_id="acme-corp",
            user_role="viewer",
            internal_db_dsn="postgres://svc:TOP_SECRET@10.0.4.12:5432/orders",
        )
    )
    admin_ctx = RunContextWrapper(
        AppContext(
            tenant_id="acme-corp",
            user_role="admin",
            internal_db_dsn="postgres://svc:TOP_SECRET@10.0.4.12:5432/orders",
        )
    )

    if AGENTS_AVAILABLE:
        agent = build_support_agent()
        print("LLM-Visible Schema for 'lookup_order' (notice NO ctx / internal_db_dsn!):")
        print(json.dumps(lookup_order.params_json_schema, indent=2))
        viewer_enabled = issue_refund.is_enabled(viewer_ctx, agent)
        if inspect.isawaitable(viewer_enabled):
            viewer_enabled = await viewer_enabled
        admin_enabled = issue_refund.is_enabled(admin_ctx, agent)
        if inspect.isawaitable(admin_enabled):
            admin_enabled = await admin_enabled
        print(f"\nDynamic is_enabled(issue_refund) for viewer: {viewer_enabled}")
        print(f"Dynamic is_enabled(issue_refund) for admin : {admin_enabled}")
    else:
        print(f"Dynamic is_admin_user(viewer): {is_admin_user(viewer_ctx, None)}")
        print(f"Dynamic is_admin_user(admin) : {is_admin_user(admin_ctx, None)}")

    print("\nExecuting lookup_order with RunContextWrapper:")
    print(" ", await _lookup_order_impl(viewer_ctx, "ORD-1001"))

    print("\nTesting failure_error_function secret redaction on simulated DB crash:")
    try:
        await _issue_refund_impl(admin_ctx, "ORD-9999", "customer request")
    except Exception as exc:
        safe_msg = sanitize_tool_error(admin_ctx, exc)
        print(f"  Raw internal error (logged only) : {exc}")
        print(f"  Sanitized message sent to LLM    : {safe_msg}")
        assert "TOP_SECRET" not in safe_msg and "10.0.4.12" not in safe_msg


async def run_live() -> None:
    """Run live agent with RunContextWrapper[AppContext] dependency injection."""
    agent = build_support_agent()
    app_ctx = AppContext(
        tenant_id="acme-corp",
        user_role="admin",
        internal_db_dsn=os.getenv("ORDERS_DB_DSN", "postgres://local-mock"),
    )
    result = await Runner.run(
        agent,
        "Please check status of order ORD-1001 and issue a refund because item arrived damaged.",
        context=app_ctx,
    )
    print(result.final_output)
    print("\nServer-side Audit Log:", app_ctx.audit_log)


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI Agents SDK Function Tools demo.")
    parser.add_argument("--dry-run", action="store_true", help="Run local schema, RBAC & redaction checks.")
    args = parser.parse_args()

    if args.dry_run or not AGENTS_AVAILABLE or not os.getenv("OPENAI_API_KEY"):
        if not args.dry_run:
            print(
                "[INFO] Running --dry-run (requires 'openai-agents' and OPENAI_API_KEY for live run).",
                file=sys.stderr,
            )
        asyncio.run(run_dry_run())
        return 0

    asyncio.run(run_live())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
