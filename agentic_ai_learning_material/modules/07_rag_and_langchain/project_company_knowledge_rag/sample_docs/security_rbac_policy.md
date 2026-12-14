<!-- acl: department=security; allowed_roles=security,engineering,admin -->
# Enterprise Security & RBAC Policy

## Document-Level Access Control (RAG Systems)

### Zero-Trust Pre-Filtering Rule
All retrieval-augmented generation (RAG) services querying company knowledge MUST enforce access control lists (ACLs) at the vector database pre-filter layer (`metadata.allowed_roles`). Post-filtering retrieved chunks in Python application memory is strictly prohibited because it causes count side-channels and starves authorized results.

### Role Definitions
- `public`: Company-wide handbooks, office hours, and general benefits. Readable by all authenticated employees and contractors.
- `engineering`: Architecture RFCs, runbooks, Qdrant operational guides, and postmortems.
- `security`: Incident response playbooks, IAM key rotation schedules, and audit compliance reports.
- `hr`: Compensation bands, performance review calibration notes, and parental leave administration.

## Secret & PII Handling

### Ingestion Redaction Gate
API keys (`sk-...`, `AIza...`, `hf_...`), private RSA blocks, and customer SSNs must be redacted prior to external embedding API calls. Never store raw credentials inside vector payloads or observability traces.

### Semantic Cache Isolation
Semantic caches MUST partition lookup keys by the caller's normalized principal hash. Caching private or role-restricted answers under a global vector key is a SEV-1 security violation.
