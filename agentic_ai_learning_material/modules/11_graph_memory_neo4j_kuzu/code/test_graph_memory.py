"""Runnable Graph Memory Test Suite (zero external DB dependencies required).

Verifies the full Graph Memory Test Pyramid:
1. Canonicalization & Cypher injection validation
2. Idempotent MERGE deduplication (nodes & edges)
3. Multi-hop traversal (1-hop, 2-hop, 3-hop, and cycle safety)
4. Temporal fact invalidation & point-in-time historical recall
5. Strict multi-tenant isolation & tenant deletion
6. Mem0 + Neo4j config & Cypher builder sanity checks

Run with:
    python3 test_graph_memory.py
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from kuzu_local_graph_memory import (
    KUZU_AVAILABLE,
    EntityCanonicalizer,
    GraphTriple,
    InMemoryPropertyGraph,
    KuzuGraphStore,
    LocalGraphMemoryAgent,
)
from neo4j_mem0_agent import (
    build_mem0_graph_config,
    validate_cypher_identifier,
)


class TestCanonicalizationAndSecurity(unittest.TestCase):
    """Layer 1: Canonicalization and Cypher identifier allowlist tests."""

    def test_alias_canonicalization_collapses_variants(self) -> None:
        canon = EntityCanonicalizer()
        id_nyc = canon.canonical_id("NYC", "City")
        id_ny = canon.canonical_id("New York.", "City")
        id_full = canon.canonical_id("  new   york city ", "City")
        self.assertEqual(id_nyc, id_ny)
        self.assertEqual(id_ny, id_full)
        self.assertEqual(id_nyc, "city:new_york_city")

    def test_cypher_identifier_blocks_injection(self) -> None:
        self.assertEqual(validate_cypher_identifier("works_at"), "WORKS_AT")
        with self.assertRaises(ValueError):
            validate_cypher_identifier("WORKS_AT]->(x) DETACH DELETE x //")
        with self.assertRaises(ValueError):
            validate_cypher_identifier("123_INVALID")

    def test_mem0_config_reads_environment(self) -> None:
        old_uri = os.environ.get("NEO4J_URI")
        old_pw = os.environ.get("NEO4J_PASSWORD")
        try:
            os.environ["NEO4J_URI"] = "neo4j+s://unit-test.databases.neo4j.io"
            os.environ["NEO4J_PASSWORD"] = "ephemeral-test-secret"
            cfg = build_mem0_graph_config()
            self.assertEqual(cfg["graph_store"]["provider"], "neo4j")
            self.assertEqual(
                cfg["graph_store"]["config"]["url"],
                "neo4j+s://unit-test.databases.neo4j.io",
            )
            self.assertEqual(
                cfg["graph_store"]["config"]["password"],
                "ephemeral-test-secret",
            )
        finally:
            if old_uri is None:
                os.environ.pop("NEO4J_URI", None)
            else:
                os.environ["NEO4J_URI"] = old_uri
            if old_pw is None:
                os.environ.pop("NEO4J_PASSWORD", None)
            else:
                os.environ["NEO4J_PASSWORD"] = old_pw


class TestIdempotentMergeAndMultiHop(unittest.TestCase):
    """Layer 2: Idempotent MERGE and cycle-safe multi-hop traversal tests."""

    def setUp(self) -> None:
        self.graph = InMemoryPropertyGraph()
        self.tenant = "tenant_alpha"

    def test_idempotent_merge_prevents_duplicate_nodes_and_edges(self) -> None:
        t1 = GraphTriple("Alice", "LIVES_IN", "NYC", "Person", "City", confidence=0.80)
        t2 = GraphTriple("Alice", "LIVES_IN", "New York", "Person", "City", confidence=0.95)

        self.graph.upsert_triple(self.tenant, t1, timestamp="2025-01-01T00:00:00+00:00")
        self.graph.upsert_triple(self.tenant, t2, timestamp="2025-01-02T00:00:00+00:00")
        self.graph.upsert_triple(self.tenant, t2, timestamp="2025-01-03T00:00:00+00:00")

        self.assertEqual(self.graph.count_entities(self.tenant), 2)
        self.assertEqual(self.graph.count_edges(self.tenant, active_only=True), 1)
        facts = self.graph.query_k_hop(self.tenant, "Alice", max_hops=1)
        self.assertEqual(len(facts), 1)
        self.assertAlmostEqual(facts[0].confidence, 0.95)

    def test_three_hop_reasoning_and_cycle_safety(self) -> None:
        # 3-hop chain: Alice -> Acme -> Zurich -> CET
        # Plus a cycle: Alice <-> Bob
        triples = [
            GraphTriple("Alice", "WORKS_AT", "Acme", "Person", "Company"),
            GraphTriple("Acme", "LOCATED_IN", "Zurich", "Company", "City"),
            GraphTriple("Zurich", "TIMEZONE_IS", "CET", "City", "Timezone"),
            GraphTriple("Alice", "KNOWS", "Bob", "Person", "Person"),
            GraphTriple("Bob", "KNOWS", "Alice", "Person", "Person"),
        ]
        for idx, triple in enumerate(triples):
            self.graph.upsert_triple(
                self.tenant,
                triple,
                timestamp=f"2025-01-0{idx + 1}T00:00:00+00:00",
            )

        facts_2hop = self.graph.query_k_hop(self.tenant, "Alice", max_hops=2)
        predicates_2hop = {(f.hop, f.predicate, f.dst_name) for f in facts_2hop}
        self.assertIn((1, "WORKS_AT", "Acme"), predicates_2hop)
        self.assertIn((2, "LOCATED_IN", "Zurich"), predicates_2hop)
        self.assertNotIn((3, "TIMEZONE_IS", "CET"), predicates_2hop)

        facts_3hop = self.graph.query_k_hop(self.tenant, "Alice", max_hops=3)
        predicates_3hop = {(f.hop, f.predicate, f.dst_name) for f in facts_3hop}
        self.assertIn((3, "TIMEZONE_IS", "CET"), predicates_3hop)


class TestTemporalInvalidation(unittest.TestCase):
    """Layer 3: Bi-temporal fact invalidation and non-exclusive edge preservation."""

    def setUp(self) -> None:
        self.agent = LocalGraphMemoryAgent(backend=InMemoryPropertyGraph())
        self.tenant = "tenant_temporal"

    def test_exclusive_relations_invalidate_old_facts(self) -> None:
        self.agent.remember(
            self.tenant,
            "Alice lives in NYC. Alice works at BetaCorp.",
            timestamp="2024-03-01T10:00:00+00:00",
        )
        self.agent.remember(
            self.tenant,
            "Alice moved to Berlin. Alice joined Acme.",
            timestamp="2025-06-01T10:00:00+00:00",
        )

        active_facts = self.agent.backend.query_k_hop(
            self.tenant, "Alice", max_hops=1, include_expired=False
        )
        active_pairs = {(f.predicate, f.dst_name) for f in active_facts}
        self.assertEqual(active_pairs, {("LIVES_IN", "Berlin"), ("WORKS_AT", "Acme")})

        # Total edges = 4 (2 expired + 2 active)
        self.assertEqual(self.agent.backend.count_edges(self.tenant, active_only=False), 4)
        self.assertEqual(self.agent.backend.count_edges(self.tenant, active_only=True), 2)

        # Point-in-time historical audit as of 2024-08-01
        historical = self.agent.backend.query_k_hop(
            self.tenant,
            "Alice",
            max_hops=1,
            as_of="2024-08-01T00:00:00+00:00",
        )
        hist_pairs = {(f.predicate, f.dst_name) for f in historical}
        self.assertEqual(hist_pairs, {("LIVES_IN", "NYC"), ("WORKS_AT", "BetaCorp")})

    def test_non_exclusive_relations_coexist(self) -> None:
        self.agent.remember(self.tenant, "Alice knows Bob.", timestamp="2025-01-01T00:00:00+00:00")
        self.agent.remember(self.tenant, "Alice knows Carol.", timestamp="2025-01-02T00:00:00+00:00")

        facts = self.agent.backend.query_k_hop(self.tenant, "Alice", max_hops=1)
        known = {f.dst_name for f in facts if f.predicate == "KNOWS"}
        self.assertEqual(known, {"Bob", "Carol"})


class TestTenantIsolation(unittest.TestCase):
    """Layer 4: Multi-tenant data isolation and GDPR purge tests."""

    def setUp(self) -> None:
        self.agent = LocalGraphMemoryAgent(backend=InMemoryPropertyGraph())
        self.agent.remember(
            "tenant_a",
            "Alice works at SecretAlpha. SecretAlpha is headquartered in Tokyo.",
            timestamp="2025-01-01T00:00:00+00:00",
        )
        self.agent.remember(
            "tenant_b",
            "Alice works at PublicBeta. PublicBeta is headquartered in Austin.",
            timestamp="2025-01-01T00:00:00+00:00",
        )

    def test_identical_entity_names_never_leak_across_tenants(self) -> None:
        facts_a = self.agent.backend.query_k_hop("tenant_a", "Alice", max_hops=2)
        facts_b = self.agent.backend.query_k_hop("tenant_b", "Alice", max_hops=2)

        names_a = {f.dst_name for f in facts_a}
        names_b = {f.dst_name for f in facts_b}

        self.assertEqual(names_a, {"SecretAlpha", "Tokyo"})
        self.assertEqual(names_b, {"PublicBeta", "Austin"})
        self.assertTrue(names_a.isdisjoint(names_b))

    def test_delete_tenant_does_not_affect_other_tenants(self) -> None:
        removed = self.agent.backend.delete_tenant("tenant_a")
        self.assertEqual(removed, 3)
        self.assertEqual(self.agent.backend.count_entities("tenant_a"), 0)
        self.assertEqual(self.agent.backend.count_edges("tenant_a"), 0)

        facts_b = self.agent.backend.query_k_hop("tenant_b", "Alice", max_hops=2)
        self.assertEqual({f.dst_name for f in facts_b}, {"PublicBeta", "Austin"})


@unittest.skipUnless(KUZU_AVAILABLE, "Optional Kuzu engine test (pip install kuzu)")
class TestOptionalKuzuIntegration(unittest.TestCase):
    """Runs identical invariants against real embedded Kuzu when installed."""

    def test_kuzu_temporal_and_multihop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = KuzuGraphStore(Path(tmpdir) / "graph.kuzu")
            agent = LocalGraphMemoryAgent(backend=store)
            agent.remember("t1", "Alice lives in NYC.", timestamp="2024-01-01T00:00:00+00:00")
            agent.remember("t1", "Alice moved to Berlin.", timestamp="2025-01-01T00:00:00+00:00")
            facts = store.query_k_hop("t1", "Alice", max_hops=1)
            self.assertEqual([(f.predicate, f.dst_name) for f in facts], [("LIVES_IN", "Berlin")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
