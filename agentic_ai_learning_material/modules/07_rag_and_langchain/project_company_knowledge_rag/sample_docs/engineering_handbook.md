<!-- acl: department=engineering; allowed_roles=engineering,sre,admin -->
# Engineering & Infrastructure Handbook

## Vector Database Operations (Qdrant)

### Backup & Snapshot Schedule
Production Qdrant clusters run automated collection snapshots every 6 hours to encrypted S3 buckets (`s3://acme-prod-qdrant-snapshots/`). Retention is 30 days for daily snapshots and 7 days for 6-hour incremental snapshots.
Before performing any collection schema migration or HNSW `m` / `ef_construct` rebuild, engineers must trigger a manual snapshot via the `/collections/{name}/snapshots` endpoint and verify checksums.

### HNSW & Quantization Standards
- Default embedding dimension is `1536` (`text-embedding-3-small`) with `Cosine` distance.
- Standard HNSW configuration: `m=16`, `ef_construct=100`.
- Collections exceeding 5 million vectors must enable Int8 Scalar Quantization (`always_ram=true`) to maintain sub-30ms p95 search latency.

## Production Incident Escalation

### Severity Levels
- **SEV-1:** Customer-facing outage or data-security incident. Page on-call SRE within 5 minutes via PagerDuty (`#inc-sev1`).
- **SEV-2:** Degraded latency (`p95 > 1.5s`) or ingestion lag exceeding 15 minutes. Acknowledge within 15 minutes.

### Postmortem SLA
Every SEV-1 and SEV-2 incident requires a blameless postmortem published in Confluence within 48 hours of resolution, including timeline, root cause, and tracked remediation Jira tickets.
