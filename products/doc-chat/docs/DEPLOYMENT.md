# Deploying DocChat

Everything here is free and open source: Docker, nginx, Postgres with pgvector,
Chroma, Valkey (the
BSD-licensed Redis fork; real Redis works too), Kubernetes and kustomize. Nothing
provisions paid cloud resources.

## Architecture

```
            ┌──────────────┐
 clients ──▶│ nginx/ingress│   TLS, body limit, round-robin with retry
            └──────┬───────┘
          ┌────────┼────────┐
          ▼        ▼        ▼
       ┌─────┐  ┌─────┐  ┌─────┐   API replicas (stateless, 1 uvicorn worker each)
       │ api │  │ api │  │ api │   /health = liveness, /ready = readiness
       └──┬──┘  └──┬──┘  └──┬──┘
          │  ┌─────┴────────┘
          ▼  ▼                ▼
     ┌─────────┐        ┌────────┐  rate-limit buckets, conversation history,
     │ Chroma  │        │ Valkey │  answer cache (append-only file on a volume)
     │ server  │        └────────┘
     └────┬────┘
          ▼
   persistent volume ──▶ nightly backup (gzip JSONL) ──▶ copy off the host
```

| Concern | How it is handled |
|---|---|
| Shared document storage | `VECTOR_BACKEND=pgvector` keeps chunks in Postgres, which can run with replicas and automatic failover. Or `CHROMA_HOST` points every replica at one Chroma server on a persistent volume (no failover). Either way a PDF uploaded through one replica is searchable from all of them. Without either, each process has its own embedded store at `CHROMA_PATH`. |
| Session state across replicas | `REDIS_URL`: conversation history and the answer cache live in Valkey (TTL `SESSION_TTL_S`, default 24 h), so consecutive requests of one session can land on different replicas. Cache invalidation after an upload is a per-session generation counter. |
| Rate limits across replicas | One token bucket per API key in Valkey, updated atomically by a Lua script using the server clock. If Valkey is down the API keeps serving: per-replica limits, no history, no cache, and `/ready` reports `"redis": "degraded"` (the replica stays in rotation). |
| Health | `/health`: process is up (liveness, no dependencies). `/ready`: engine loaded and the Chroma collection reachable, otherwise `503` with the failing check named. |
| Zero-downtime deploys | Rolling update with `maxUnavailable: 0`, readiness gating, `preStop` pause and a 30 s graceful uvicorn shutdown. |
| Backups | `scripts/chroma_backup.py export / verify / restore`: a portable dump (ids, documents, metadata, embeddings) that restores without re-embedding and across Chroma versions. |

### Single node versus several replicas

Open-source Chroma is a single node, so the Chroma server is the one stateful
piece holding user documents: it runs on a persistent volume, restarts quickly,
and is backed up nightly. While it is down, replicas report not-ready.

Free single-instance hosts (Koyeb, Hugging Face Spaces, see the README) work
for demos, but their disks are ephemeral: uploaded documents disappear on every
restart or redeploy. Use one of the options below when documents must persist.

## Option A: one machine with docker compose

Good for a single VM or a spare machine (any free-tier VM with 4 GB RAM or more works).

```bash
cp .env.example .env     # set OIDC_ISSUER, OIDC_AUDIENCE and GROQ_API_KEY
docker compose -f docker-compose.prod.yml up -d --build --wait
curl -fsS localhost:8080/ready
TOKEN=<access token from your identity provider>
curl -fsS -X POST localhost:8080/upload -H "Authorization: Bearer $TOKEN" -F "files=@paper.pdf"
curl -fsS -X POST localhost:8080/chat -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"What is the main finding?"}'
```

* The Streamlit UI: `docker compose -f docker-compose.prod.yml --profile ui up -d`
  (port `UI_PORT`, default 8501, bound to 127.0.0.1). It is a sign-in-gated
  client of the API through nginx and has no network route to Chroma or Valkey.
  Put TLS in front of it before exposing it beyond the host.

* Scale: `API_REPLICAS=4 docker compose -f docker-compose.prod.yml up -d --wait`.
  nginx re-resolves the replicas every 5 s and retries a request on another
  replica if one does not accept the connection within 1 s.
* Only nginx publishes a port (`HTTP_PORT`, default 8080). Chroma and Valkey are
  reachable only on the internal network. Put TLS in front (for example Caddy,
  or a free Cloudflare Tunnel) before exposing it to the internet.
* Upgrade: `git pull && docker compose -f docker-compose.prod.yml up -d --build --wait`.
* `LLM_MIN_INTERVAL_S` (default 2 s) paces Groq calls per process for the free
  tier. With N replicas the combined pace is N times faster: lower N or raise
  the interval if Groq starts returning 429s.
* Containers run read-only, as a non-root user, with all capabilities dropped.

## Option B: Kubernetes

Manifests are plain kustomize in `deploy/k8s/base`; `deploy/k8s/overlays/ci` is
the small overlay CI deploys to a kind cluster. Free ways to run them: k3s on
one or more VMs, kind or minikube for testing.

```bash
# 1. Build and push the image somewhere your cluster can pull from (GHCR is free
#    for public images), then point kustomization.yaml `images:` at it.
docker build -t ghcr.io/<you>/docchat:<tag> -f products/doc-chat/Dockerfile ../.. && docker push ghcr.io/<you>/docchat:<tag>

# 2. Secrets (gitignored file):
cp deploy/k8s/base/secrets.env.example deploy/k8s/base/secrets.env && $EDITOR deploy/k8s/base/secrets.env

# 3. Deploy and wait.
kubectl apply -k deploy/k8s/base
kubectl -n docchat rollout status deploy/api
```

What you get: namespace with the `restricted` Pod Security Standard; Chroma
StatefulSet with a 10 Gi volume; Valkey with a 1 Gi volume; the API
Deployment (2 replicas, startup/liveness/readiness probes, spread across nodes,
PodDisruptionBudget, HPA 2 to 6 replicas at 70% CPU, which needs metrics-server,
included in k3s); NetworkPolicies so only API and job pods can reach Chroma and
Valkey; an Ingress (edit the host; add TLS with cert-manager and Let's Encrypt);
and the nightly backup CronJob.

Edit the Ingress host, `CORS_ORIGINS` and the image in `kustomization.yaml`
before applying. The Streamlit UI is not part of the manifests; host it
separately with `DOCCHAT_API_URL` set to the API's URL (it is an API client
behind sign-in and needs no other config).
On k3s, change `ingressClassName` to `traefik`.

## Security

* **Chroma has open advisories with no fix** (see `.pip-audit-baseline`), including
  remote code execution through the Chroma server API. The deployment is safe only
  while nothing but the API (and the backup job) can reach Chroma: compose publishes
  no Chroma port and keeps it on the `backend` network; Kubernetes admits only pods
  labelled `chroma-client: "true"`. NetworkPolicy is enforced only by CNIs that
  support it (Calico, Cilium, k3s's default); on a CNI that ignores it, Chroma is
  reachable from every pod in the cluster.
* **`/metrics` has no auth.** nginx returns 404 for it and the Ingress routes only the
  API's own paths; scrape replicas directly inside the network.
* **Valkey has no password** and holds conversation history: keep it on the internal
  network exactly like Chroma.
* **The Streamlit UI** is an API client behind sign-in and is bound to 127.0.0.1;
  put TLS in front of it before exposing it.

## Backups and restore

The docker compose stack keeps documents in Postgres (pgvector) together with the
tenants and the audit log, so one `pg_dump` covers all of it. Kubernetes still
runs Chroma until CloudNativePG lands, and the Chroma rows below apply there and
to compose installs that keep `VECTOR_BACKEND=chroma`.

| Postgres (compose) | |
|---|---|
| Scheduled backup | cron: `15 2 * * * cd /srv/docchat && deploy/backup.sh` (keeps the newest 14; `KEEP=` to change) |
| Backup now | `deploy/backup.sh`: `pg_dump` custom format to `backups/pg-<time>.dump`, checked with `pg_restore --list` before it counts |
| Restore | `deploy/restore.sh backups/pg-<time>.dump`: replaces every table in the dump in one transaction; replicas are not ready while the chunks table is missing and recover on their next probe |

With Chroma the state that matters is the Chroma data: every uploaded document's chunks and
embeddings. Conversation history in Valkey is persisted to its volume (append-only
file) but is short-lived by design (24 h TTL) and is not part of the backups.

| | docker compose | Kubernetes |
|---|---|---|
| Scheduled backup | cron: `15 2 * * * cd /srv/docchat && deploy/backup.sh` | CronJob `chroma-backup`, 02:15 UTC, keeps 14 |
| Backup now | `deploy/backup.sh` | `kubectl -n docchat create job backup-now --from=cronjob/chroma-backup` |
| Restore | `deploy/restore.sh backups/<file> [--replace]` | `kubectl -n docchat cp <file> <api-pod>:/tmp/b.jsonl.gz` then `kubectl -n docchat exec <api-pod> -- python scripts/chroma_backup.py restore --in /tmp/b.jsonl.gz [--replace]` |

* Every backup is written to a temporary name and renamed only when complete,
  then `verify` re-reads it and checks the row counts against the footer.
* Restore without `--replace` upserts (puts back missing or changed rows, deletes
  nothing). With `--replace` each collection is dropped and rebuilt: replicas
  report not-ready until it finishes, then recover on their next readiness probe.
* **Keep a copy off the machine or cluster.** A backup on the same disk does not
  survive losing that disk. Free options: `rclone` to a free-tier object store,
  or simply `rsync`/`scp` to another machine you own.
* CI runs the full drill on every change to the deployment: back up Postgres,
  drop the chunks table, see `/ready` turn 503, restore, see it turn 200 and
  answer from the restored document again.

## Capacity and scaling

See [LOAD_TEST.md](LOAD_TEST.md) for measured numbers. Each `/chat` embeds the
question and makes one Groq call; each `/upload` parses and embeds the PDF on
CPU, which is the heaviest thing the API does. Throughput is set by the LLM
provider (and `LLM_MIN_INTERVAL_S`), so scale replicas for concurrency, uploads
and availability, and raise provider quotas for throughput.

## Configuration reference (deployment)

| Variable | Default | Purpose |
|---|---|---|
| `VECTOR_BACKEND` | `chroma` | `pgvector` keeps document chunks in Postgres with the pgvector extension, scoped by tenant, instead of Chroma. Postgres brings replicas, automatic failover (e.g. CloudNativePG) and point-in-time backups. |
| `VECTOR_DATABASE_URL` | `DATABASE_URL` | Postgres for `VECTOR_BACKEND=pgvector` (`postgresql+psycopg://user:pass@host/db`). The table and indexes are created on first start. |
| `CHROMA_HOST` / `CHROMA_PORT` / `CHROMA_SSL` | unset / `8000` / `false` | Use a shared Chroma server instead of the embedded store at `CHROMA_PATH`. |
| `CHROMA_AUTH_TOKEN` | unset | Sent as `Authorization: Bearer` (for an auth proxy in front of Chroma). |
| `REDIS_URL` | unset | Share rate limits, history and answer cache across replicas, e.g. `redis://valkey:6379/0`. |
| `SESSION_TTL_S` | `86400` | How long idle history and cached answers stay in Valkey. |
| `LLM_MIN_INTERVAL_S` | `2.0` | Minimum gap between Groq calls per process; `0` disables. |
| `LLM_PROVIDER` | `groq` | `groq` or `ollama` (self-hosted). `fake` returns a canned answer after `FAKE_LLM_LATENCY_S`. Load tests only. |
| `LLM_FALLBACK` | _(empty)_ | Second provider (`ollama` or `groq`) used when the first fails or its circuit breaker is open. |
| `LLM_BREAKER_THRESHOLD` | `5` | Consecutive failed requests before a provider is skipped; `0` disables. |
| `LLM_BREAKER_RESET_S` | `30` | How long a tripped provider is skipped before one trial request. |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1` | Proxies whose `X-Forwarded-For` uvicorn trusts. `*` only when the API is reachable solely through the proxy (as in both setups here). |

## Runbook

| Symptom | Check | Fix |
|---|---|---|
| All replicas not ready, `vector_store: failed` | `kubectl -n docchat get pods -l app.kubernetes.io/name=chroma`, Chroma logs | Restart Chroma; if the volume is lost, restore the latest backup. |
| `/ready` shows `redis: degraded` | Valkey pod/container | Restart Valkey. The API keeps serving with per-replica limits and no history meanwhile. |
| Answers say "temporarily unavailable" | Groq status and quota, `llm_circuit_open` | Groq is rate limiting or down: raise `LLM_MIN_INTERVAL_S`, lower replicas, or set `LLM_FALLBACK=ollama` with a local model. |
| Upload `504` | PDF size, `UPLOAD_TIMEOUT_S`, CPU | Large or scanned PDFs take longer to embed; raise CPU or the timeout. |
| Many `429` | Per-key budget (`RATE_LIMIT_PER_MINUTE`) | Raise the limit or issue the caller a separate key. |
| Pods restart in a loop | `kubectl describe pod`, OOMKilled? | Raise the memory limit (the embedding model plus a large PDF needs about 1 to 1.5 GiB). |

## Moving documents from Chroma to Postgres + pgvector

1. Run a Postgres with the pgvector extension (the `pgvector/pgvector:pg17` image, or `CREATE EXTENSION vector` on a managed Postgres that offers it) and set `VECTOR_DATABASE_URL` (or `DATABASE_URL`).
2. `python scripts/migrate_to_pgvector.py --dry-run` shows how many chunks Chroma holds; without `--dry-run` it copies them, embeddings included, so nothing is re-embedded. Chunks from before tenants existed go to the default tenant. It is safe to run again.
3. Set `VECTOR_BACKEND=pgvector` and restart the API. `/ready` checks Postgres instead of Chroma.
4. Keep the Chroma volume until you have checked answers; going back is `VECTOR_BACKEND=chroma`. Uploads made after the switch exist only in Postgres.
