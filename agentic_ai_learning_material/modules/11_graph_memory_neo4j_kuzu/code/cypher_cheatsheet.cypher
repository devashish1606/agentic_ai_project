// ============================================================================
// Module 11: Production Cypher Cheatsheet for Agent Graph Memory (Neo4j 5+)
// ============================================================================
// Conventions:
//   - Every node carries `tenant_id` + `canonical_id` for strict isolation.
//   - Edges use bi-temporal fields: `valid_from`, `valid_until`, `observed_at`.
//   - `valid_until IS NULL` denotes a currently active real-world fact.
//   - Always pass `$param` bindings in application code; never string-format!
// ============================================================================


// ----------------------------------------------------------------------------
// 1. SCHEMA, CONSTRAINTS & INDEXES (Run once during bootstrap)
// ----------------------------------------------------------------------------

// Composite uniqueness constraint prevents duplicate entities per tenant
// and enables O(1) NodeUniqueIndexSeek during MERGE.
CREATE CONSTRAINT entity_tenant_canonical_unique IF NOT EXISTS
FOR (e:Entity)
REQUIRE (e.tenant_id, e.canonical_id) IS UNIQUE;

// Range index on edge temporal state speeds up active-edge filtering.
CREATE INDEX rel_valid_until_idx IF NOT EXISTS
FOR ()-[r:RELATES_TO]-()
ON (r.valid_until);

// Range index on tenant_id + name for exact entity lookup.
CREATE INDEX entity_tenant_name_idx IF NOT EXISTS
FOR (e:Entity)
ON (e.tenant_id, e.name);

// HNSW Vector Index for hybrid semantic seed discovery (1536 dims = OpenAI).
CREATE VECTOR INDEX entity_embedding_idx IF NOT EXISTS
FOR (e:Entity)
ON (e.embedding)
OPTIONS {
  indexConfig: {
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
  }
};


// ----------------------------------------------------------------------------
// 2. IDEMPOTENT MERGE UPSERT (Single Fact)
// ----------------------------------------------------------------------------
// IMPORTANT: Always MERGE source node and target node separately BEFORE merging
// the relationship. Merging `(a)-[r]->(b)` in one clause creates duplicates
// when `a` and `b` exist without `r`!
//
// Parameters:
//   $tenant_id, $src_id, $src_name, $src_type,
//   $dst_id, $dst_name, $dst_type, $predicate, $confidence, $now
MERGE (s:Entity {tenant_id: $tenant_id, canonical_id: $src_id})
  ON CREATE SET
    s.name = $src_name,
    s.entity_type = $src_type,
    s.created_at = datetime($now),
    s.mention_count = 1
  ON MATCH SET
    s.last_seen = datetime($now),
    s.mention_count = coalesce(s.mention_count, 0) + 1
MERGE (o:Entity {tenant_id: $tenant_id, canonical_id: $dst_id})
  ON CREATE SET
    o.name = $dst_name,
    o.entity_type = $dst_type,
    o.created_at = datetime($now),
    o.mention_count = 1
  ON MATCH SET
    o.last_seen = datetime($now),
    o.mention_count = coalesce(o.mention_count, 0) + 1
MERGE (s)-[r:RELATES_TO {
    tenant_id: $tenant_id,
    predicate: $predicate,
    is_active: true
}]->(o)
  ON CREATE SET
    r.valid_from = datetime($now),
    r.valid_until = null,
    r.observed_at = datetime($now),
    r.confidence = $confidence
  ON MATCH SET
    r.observed_at = datetime($now),
    r.confidence = CASE
      WHEN $confidence > coalesce(r.confidence, 0.0) THEN $confidence
      ELSE r.confidence
    END
RETURN s.canonical_id AS src, r.predicate AS pred, o.canonical_id AS dst;


// ----------------------------------------------------------------------------
// 3. TEMPORAL INVALIDATION / SUPERSEDING EXCLUSIVE FACTS
// ----------------------------------------------------------------------------
// Example: User changed jobs ("WORKS_AT") or moved cities ("LIVES_IN").
// Step A: Close any currently active edge for the same (src, predicate) that
//         points to a DIFFERENT destination object.
// Step B: Upsert the new active edge.
//
// Parameters: $tenant_id, $src_id, $src_name, $dst_id, $dst_name,
//             $predicate, $confidence, $now
MATCH (s:Entity {tenant_id: $tenant_id, canonical_id: $src_id})
OPTIONAL MATCH (s)-[old:RELATES_TO {
    tenant_id: $tenant_id,
    predicate: $predicate,
    is_active: true
}]->(prev:Entity)
WHERE prev.canonical_id <> $dst_id
SET old.valid_until = datetime($now),
    old.is_active = false,
    old.superseded_by = $dst_id
WITH s
MERGE (o:Entity {tenant_id: $tenant_id, canonical_id: $dst_id})
  ON CREATE SET o.name = $dst_name, o.created_at = datetime($now)
  ON MATCH SET  o.last_seen = datetime($now)
MERGE (s)-[r:RELATES_TO {
    tenant_id: $tenant_id,
    predicate: $predicate,
    is_active: true
}]->(o)
  ON CREATE SET
    r.valid_from = datetime($now),
    r.valid_until = null,
    r.observed_at = datetime($now),
    r.confidence = $confidence
  ON MATCH SET
    r.observed_at = datetime($now)
RETURN s.canonical_id AS src, r.predicate AS pred, o.canonical_id AS dst;


// ----------------------------------------------------------------------------
// 4. BATCH INGESTION WITH UNWIND (1 Network Round-Trip for N Triples)
// ----------------------------------------------------------------------------
// Parameters: $tenant_id, $now,
//   $triples = [{src_id, src_name, dst_id, dst_name, predicate, confidence}, ...]
UNWIND $triples AS row
MERGE (s:Entity {tenant_id: $tenant_id, canonical_id: row.src_id})
  ON CREATE SET s.name = row.src_name, s.created_at = datetime($now)
  ON MATCH SET  s.last_seen = datetime($now)
MERGE (o:Entity {tenant_id: $tenant_id, canonical_id: row.dst_id})
  ON CREATE SET o.name = row.dst_name, o.created_at = datetime($now)
  ON MATCH SET  o.last_seen = datetime($now)
MERGE (s)-[r:RELATES_TO {
    tenant_id: $tenant_id,
    predicate: row.predicate,
    is_active: true
}]->(o)
  ON CREATE SET
    r.valid_from = datetime($now),
    r.valid_until = null,
    r.observed_at = datetime($now),
    r.confidence = row.confidence
RETURN count(r) AS upserted_edges;


// ----------------------------------------------------------------------------
// 5. 2-HOP CONTEXT EXPANSION (Active Facts Only + Tenant Isolated)
// ----------------------------------------------------------------------------
// Expands up to 2 hops from a seed entity, ignoring expired edges
// (`valid_until IS NULL`) and enforcing `tenant_id` on every node & edge.
//
// Parameters: $tenant_id, $seed_id
MATCH path = (seed:Entity {tenant_id: $tenant_id, canonical_id: $seed_id})
             -[r:RELATES_TO*1..2]-(neighbor:Entity)
WHERE neighbor.tenant_id = $tenant_id
  AND ALL(rel IN relationships(path)
          WHERE rel.tenant_id = $tenant_id AND rel.valid_until IS NULL)
WITH path, relationships(path) AS rels, nodes(path) AS ns
RETURN
  [n IN ns | n.name] AS entity_chain,
  [rel IN rels | {
    from: startNode(rel).name,
    predicate: rel.predicate,
    to: endNode(rel).name,
    valid_from: toString(rel.valid_from),
    confidence: rel.confidence
  }] AS active_facts,
  length(path) AS hop_distance
ORDER BY hop_distance ASC
LIMIT 30;


// ----------------------------------------------------------------------------
// 6. HYBRID VECTOR SEARCH + 2-HOP GRAPH EXPANSION
// ----------------------------------------------------------------------------
// Step 1: HNSW vector index finds top-K semantic seed entities.
// Step 2: Filter strictly by tenant_id (post-index guard!).
// Step 3: Expand 1..2 active hops to recover multi-hop context.
//
// Parameters: $query_embedding (list<float>), $tenant_id, $top_k
CALL db.index.vector.queryNodes('entity_embedding_idx', $top_k, $query_embedding)
YIELD node AS seed, score
WHERE seed.tenant_id = $tenant_id
MATCH path = (seed)-[r:RELATES_TO*1..2]-(neighbor:Entity)
WHERE neighbor.tenant_id = $tenant_id
  AND ALL(rel IN relationships(path)
          WHERE rel.tenant_id = $tenant_id AND rel.valid_until IS NULL)
RETURN
  seed.name AS seed_entity,
  score AS vector_score,
  length(path) AS hops,
  [rel IN relationships(path) |
    startNode(rel).name + ' -[' + rel.predicate + ']-> ' + endNode(rel).name
  ] AS triple_chain
ORDER BY vector_score DESC, hops ASC
LIMIT 25;


// ----------------------------------------------------------------------------
// 7. POINT-IN-TIME AUDIT QUERY (Historical State at Timestamp $as_of)
// ----------------------------------------------------------------------------
// Answers: "Where did Alice work or live on 2024-06-01?"
// Parameters: $tenant_id, $src_id, $as_of
MATCH (s:Entity {tenant_id: $tenant_id, canonical_id: $src_id})
      -[r:RELATES_TO {tenant_id: $tenant_id}]->(o:Entity {tenant_id: $tenant_id})
WHERE r.valid_from <= datetime($as_of)
  AND (r.valid_until IS NULL OR r.valid_until > datetime($as_of))
RETURN s.name AS subject, r.predicate AS predicate, o.name AS object,
       toString(r.valid_from) AS valid_from,
       toString(r.valid_until) AS valid_until;


// ----------------------------------------------------------------------------
// 8. DIAGNOSTICS & SAFE TENANT PURGE (GDPR / Right-to-Be-Forgotten)
// ----------------------------------------------------------------------------

// Inspect query plan & DB hits (check for NodeUniqueIndexSeek vs AllNodesScan):
PROFILE
MATCH (s:Entity {tenant_id: 'tenant_demo', canonical_id: 'person:alice'})
      -[r:RELATES_TO*1..2]->(o:Entity)
WHERE ALL(rel IN relationships(r) WHERE rel.valid_until IS NULL)
RETURN o.name LIMIT 10;

// Delete a single tenant's entire subgraph cleanly with DETACH DELETE:
MATCH (e:Entity {tenant_id: $tenant_id})
DETACH DELETE e;
