"""Comprehensive zero-dependency test suite for the Enterprise Agentic AI Platform.

Run directly with:
    python3 tests/test_capstone.py
or via pytest:
    pytest -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import PlatformService
from app.config import Settings
from app.graph import EnterpriseAgentWorkflow, InMemoryCheckpointer
from app.llm_router import CircuitState, LLMMessage, LLMRouter, LLMRouterError
from app.mcp_tools import MCPToolRegistry
from app.rag_and_memory import HybridRAGAndMemory
from app.tasks import AsyncChatJobPayload, JobQueueService, process_async_chat_job


class FakeClock:
    """Deterministic monotonic clock for Circuit Breaker unit tests."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestConfig(unittest.TestCase):
    def test_settings_validation_and_redaction(self) -> None:
        settings = Settings(
            mock_mode=True,
            llm_provider="mock",
            openai_api_key="sk-secret-key",
            gemini_api_key="AIza-secret",
        )
        settings.validate()
        summary = settings.redacted_summary()
        self.assertTrue(summary["openai_configured"])
        self.assertTrue(summary["gemini_configured"])
        self.assertNotIn("sk-secret-key", str(summary))
        self.assertNotIn("AIza-secret", str(summary))

    def test_invalid_provider_fails_validation(self) -> None:
        with self.assertRaises(ValueError):
            Settings(llm_provider="unknown_provider").validate()
        with self.assertRaises(ValueError):
            Settings(max_graph_steps=0).validate()


class TestLLMRouter(unittest.TestCase):
    def test_multi_provider_routing_with_mock_transport(self) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_transport(
            url: str,
            headers: Dict[str, str],
            payload: Dict[str, Any],
            timeout: float,
        ) -> Dict[str, Any]:
            calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
            return {
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "content": f"Response from {url}",
                            "tool_calls": [],
                        }
                    }
                ],
                "usage": {"total_tokens": 25},
            }

        settings = Settings(
            mock_mode=False,
            llm_provider="openai",
            llm_fallback_providers=["gemini", "ollama"],
            openai_api_key="sk-test",
            gemini_api_key="AIza-test",
            llm_max_retries=0,
        )
        router = LLMRouter(settings, transport=fake_transport, sleep_fn=lambda _: None)

        res_openai = router.complete([LLMMessage(role="user", content="hi")], provider="openai")
        self.assertEqual(res_openai.provider, "openai")
        self.assertIn("api.openai.com", calls[-1]["url"])

        res_gemini = router.complete([LLMMessage(role="user", content="hi")], provider="gemini")
        self.assertEqual(res_gemini.provider, "gemini")
        self.assertIn("generativelanguage.googleapis.com", calls[-1]["url"])

        res_ollama = router.complete([LLMMessage(role="user", content="hi")], provider="ollama")
        self.assertEqual(res_ollama.provider, "ollama")
        self.assertIn("/v1/chat/completions", calls[-1]["url"])

    def test_circuit_breaker_trips_recovers_and_falls_back(self) -> None:
        clock = FakeClock()

        def flaky_transport(
            url: str,
            headers: Dict[str, str],
            payload: Dict[str, Any],
            timeout: float,
        ) -> Dict[str, Any]:
            if "api.openai.com" in url:
                raise RuntimeError("OpenAI 503 Service Unavailable")
            return {
                "model": "gemini-2.0-flash",
                "choices": [{"message": {"content": "Recovered via Gemini"}}],
            }

        settings = Settings(
            mock_mode=False,
            llm_provider="openai",
            llm_fallback_providers=["gemini", "mock"],
            openai_api_key="sk-test",
            gemini_api_key="AIza-test",
            llm_max_retries=1,
            circuit_failure_threshold=2,
            circuit_recovery_seconds=30.0,
        )
        router = LLMRouter(
            settings,
            transport=flaky_transport,
            time_fn=clock,
            sleep_fn=lambda _: None,
        )

        # OpenAI fails twice (threshold=2), trips circuit OPEN, falls back to Gemini
        resp = router.complete([LLMMessage(role="user", content="status?")])
        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.content, "Recovered via Gemini")
        self.assertEqual(router.circuits["openai"].state, CircuitState.OPEN)

        # After cooldown, circuit transitions to HALF_OPEN
        clock.advance(31.0)
        self.assertEqual(router.circuits["openai"].state, CircuitState.HALF_OPEN)

        # If all providers fail without mock fallback, LLMRouterError is raised
        strict_settings = Settings(
            mock_mode=False,
            llm_provider="openai",
            llm_fallback_providers=[],
            openai_api_key="",
        )
        strict_router = LLMRouter(strict_settings, sleep_fn=lambda _: None)
        with self.assertRaises(LLMRouterError):
            strict_router.complete([LLMMessage(role="user", content="fail")])


class TestHybridRAGAndMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(mock_mode=True, llm_provider="mock")
        self.hybrid = HybridRAGAndMemory(self.settings)

    def test_semantic_search_and_graph_traversal(self) -> None:
        ctx = self.hybrid.retrieve("How does FastAPI_Gateway enqueue to Valkey and LangGraph?")
        self.assertGreaterEqual(len(ctx["documents"]), 1)
        self.assertGreaterEqual(len(ctx["graph_paths"]), 1)
        subjects = {p["subject"] for p in ctx["graph_paths"]}
        self.assertIn("FastAPI_Gateway", subjects)

    def test_memory_reconciliation_add_noop_update(self) -> None:
        add_res = self.hybrid.memory_layer.reconcile_and_store(
            user_id="u-1",
            text="Preferred cloud deployment target is AWS ECS Fargate in us-east-1.",
            memory_type="factual",
            key="cloud_target",
        )
        self.assertEqual(add_res["operation"], "ADD")

        noop_res = self.hybrid.memory_layer.reconcile_and_store(
            user_id="u-1",
            text="Preferred cloud deployment target is AWS ECS Fargate in us-east-1.",
            memory_type="factual",
            key="cloud_target",
        )
        self.assertEqual(noop_res["operation"], "NOOP")

        upd_res = self.hybrid.memory_layer.reconcile_and_store(
            user_id="u-1",
            text="Preferred cloud deployment target is AWS ECS Fargate in eu-west-1.",
            memory_type="factual",
            key="cloud_target",
        )
        self.assertEqual(upd_res["operation"], "UPDATE")
        self.assertEqual(upd_res["version"], 2)


class TestMCPTools(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            mock_mode=True,
            llm_provider="mock",
            workspace_root=str(PROJECT_ROOT),
        )
        self.rag = HybridRAGAndMemory(self.settings)
        self.registry = MCPToolRegistry(self.settings, self.rag)

    def test_jsonrpc_lifecycle_and_tool_execution(self) -> None:
        init_res = self.registry.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        self.assertIn("protocolVersion", init_res["result"])

        list_res = self.registry.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        names = {t["name"] for t in list_res["result"]["tools"]}
        self.assertIn("calculate_sla_budget", names)
        self.assertIn("read_workspace_doc", names)

        sla_res = self.registry.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "calculate_sla_budget",
                    "arguments": {"availability_percent": 99.9, "window_days": 30},
                },
            }
        )
        self.assertFalse(sla_res["result"]["isError"])
        self.assertAlmostEqual(
            sla_res["result"]["structuredContent"]["allowed_downtime_minutes"], 43.2
        )

    def test_workspace_path_traversal_is_blocked(self) -> None:
        err_res = self.registry.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "read_workspace_doc",
                    "arguments": {"relative_path": "../../etc/passwd"},
                },
            }
        )
        self.assertIn("error", err_res)
        self.assertEqual(err_res["error"]["code"], -32602)

        unknown_method = self.registry.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 100, "method": "nonexistent/method", "params": {}}
        )
        self.assertEqual(unknown_method["error"]["code"], -32601)


class TestCyclicGraphAndCheckpointing(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(mock_mode=True, llm_provider="mock", max_graph_steps=8)
        self.checkpointer = InMemoryCheckpointer()
        self.workflow = EnterpriseAgentWorkflow(self.settings, checkpointer=self.checkpointer)

    def test_full_workflow_with_mcp_tool_and_resumption(self) -> None:
        turn1 = self.workflow.run(
            query="Calculate our 99.95% SLA downtime budget for 30 days.",
            thread_id="thread-abc",
            user_id="architect-1",
        )
        self.assertEqual(
            turn1["trace"],
            [
                "Triage",
                "RetrieveContext",
                "ReasonAndCallMCPTools",
                "QualityCritic",
                "Checkpoint",
            ],
        )
        self.assertEqual(turn1["intent"], "tool_action")
        self.assertEqual(turn1["turn_count"], 1)
        self.assertEqual(turn1["critic_verdict"], "PASS")
        self.assertTrue(turn1["tool_observations"])
        self.assertEqual(turn1["tool_observations"][0]["tool"], "calculate_sla_budget")

        # Turn 2 resumes the same thread_id from checkpoint
        turn2 = self.workflow.run(
            query="How does LangGraph checkpointing work?",
            thread_id="thread-abc",
            user_id="architect-1",
        )
        self.assertEqual(turn2["turn_count"], 2)
        self.assertEqual(len(turn2["history"]), 4)
        self.assertEqual(len(self.checkpointer.list_checkpoints("thread-abc")), 2)

    def test_critic_retry_cycle_and_loop_guard(self) -> None:
        retry_state = self.workflow.run(
            query="Explain hybrid memory [force_retry]",
            thread_id="thread-retry",
        )
        self.assertEqual(
            retry_state["trace"],
            [
                "Triage",
                "RetrieveContext",
                "ReasonAndCallMCPTools",
                "QualityCritic",
                "ReasonAndCallMCPTools",
                "QualityCritic",
                "Checkpoint",
            ],
        )
        self.assertEqual(retry_state["critic_retries"], 1)
        self.assertEqual(retry_state["critic_verdict"], "PASS")

        # Force tight max_steps=4 so loop guard triggers cleanly
        guarded = self.workflow.run(
            query="Explain hybrid memory [force_retry]",
            thread_id="thread-guard",
            max_steps=4,
        )
        self.assertTrue(guarded["loop_guard_triggered"])
        self.assertEqual(guarded["trace"][-1], "Checkpoint")


class TestAsyncJobsAndAPIGateway(unittest.TestCase):
    def test_async_payload_validation_and_multimodal_job(self) -> None:
        with self.assertRaises(ValueError):
            AsyncChatJobPayload.from_dict({"query": "   "})
        with self.assertRaises(ValueError):
            AsyncChatJobPayload.from_dict(
                {
                    "query": "Inspect diagram",
                    "attachments": [{"kind": "image_url", "source": "ftp://invalid.local/a.png"}],
                }
            )

        payload = AsyncChatJobPayload.from_dict(
            {
                "query": "Analyze architecture diagram",
                "user_id": "u-mm",
                "attachments": [
                    {
                        "kind": "image_url",
                        "source": "https://example.com/arch.png",
                        "mime_type": "image/png",
                    }
                ],
                "mock_mode": True,
            }
        )
        result = process_async_chat_job(payload.to_dict())
        self.assertEqual(result["status"], "finished")
        self.assertEqual(result["attachments_processed"], 1)
        self.assertEqual(result["intent"], "multimodal_analysis")

    def test_platform_service_gateway_endpoints(self) -> None:
        service = PlatformService(Settings(mock_mode=True, llm_provider="mock"))
        health = service.health()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["mock_mode"])

        sync_out = service.chat_sync({"query": "Summarize Qdrant and Graph Memory", "thread_id": "t-api"})
        self.assertEqual(sync_out["critic_verdict"], "PASS")
        self.assertIn("Enterprise Agentic Synthesis", sync_out["answer"])

        enq = service.chat_enqueue({"query": "Run async multimodal RAG report"})
        self.assertTrue(enq["status_url"].startswith("/v1/jobs/"))
        job = service.get_job(enq["job_id"])
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "finished")

        rpc = service.mcp_rpc({"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": {}})
        self.assertIn("tools", rpc["result"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
