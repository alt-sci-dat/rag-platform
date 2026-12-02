# Architecture and build plan

The full design is kept as a living document: <https://claude.ai/artifact/CVKFb1z9ymhtd1B44CWn8k>. This file records the decisions that shape the code.

## Rules

1. **Products depend on the platform; platform modules depend only on modules below them; nothing depends on a product.**
2. Every platform module exposes a small interface (a Python `Protocol` or a few functions) and hides its backend, chosen by config.
3. Every data access is scoped to a tenant (`Scope = tenant_id, owner_id?, collection`); no query runs without one.
4. Only free and open-source infrastructure is required: Postgres + pgvector, Valkey, Keycloak (or the client's own OIDC provider), Ollama or vLLM. Paid model APIs are optional providers.

## Platform modules (bottom-up)

| Module | Responsibility |
| --- | --- |
| config | Typed settings validated at startup |
| observability | JSON logs, request ids, Prometheus metrics, OpenTelemetry traces, token and cost counters |
| http security | Body and rate limits, CORS, security headers, error format |
| identity | OIDC token validation, roles, browser sign-in, service accounts |
| db | Postgres pool, Alembic migrations (SQLite in tests) |
| tenancy | Organisations, members, per-tenant settings |
| audit | Append-only record of security-relevant actions |
| usage and quotas | Per-tenant metering and limits (no billing) |
| llm gateway | Provider chain, timeouts, retries, circuit breaker, per-tenant concurrency |
| retrieval | Embeddings and tenant-scoped vector search (pgvector, Chroma) |
| ingestion | Background parse, chunk and embed jobs |
| answer pipeline | Retrieve, generate, grade groundedness, cite, refuse |
| evaluation | Test sets, judges, thresholds, CI gate |
| admin API | Tenants, members, quotas, audit, usage, eval reports |

## Build plan

| Phase | Delivers |
| --- | --- |
| 0 | This monorepo: both products with history, CI per product |
| 1 | Platform core: config, observability, http security, identity extracted from the duplicated code |
| 2 | db, tenancy, audit |
| 3 | LLM gateway shared by both products (`ragplatform.llm`: provider chain, retries, circuit breakers, Groq/Ollama/vLLM over HTTP, LangChain adapter for Gemini). Per-tenant concurrency limits arrive with quotas in Phase 7 |
| 4 | Retrieval interface (`ragplatform.retrieval`: tenant-scoped vector store, pgvector and Chroma backends, Chroma-to-pgvector copy). 4b: Postgres + pgvector in compose and Kubernetes with failover and backups |
| 5 | Ingestion worker |
| 6 | Shared answer pipeline (citations + guardrail in both) |
| 7 | Browser sign-in, service accounts, admin API and page, quotas |
| 8 | Shared eval harness, Doc-Chat quality gate, Helm chart, signed images, client install guide |
