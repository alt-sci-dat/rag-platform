# Deploying Eval RAG Agent

Everything here is free and open source: Docker, nginx, Chroma, Valkey (the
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
     ┌─────────┐        ┌────────┐
     │ Chroma  │        │ Valkey │  shared rate-limit buckets (ephemeral)
     │ server  │        └────────┘
     └────┬────┘
          ▼
   persistent volume ──▶ nightly backup (gzip JSONL) ──▶ copy off the host
```

| Concern | How it is handled |
|---|---|
| Shared vector storage | `CHROMA_HOST` points every replica at one Chroma server on a persistent volume. Without it, each process uses the embedded index baked into the image. |
| Seeding the index | `scripts/build_index.py` (compose service `seed-index`, Kubernetes Job `seed-index`). Content-derived ids + upsert + stale-chunk removal, so re-running it on a live server never leaves an empty or duplicated index. |
| Rate limits across replicas | `REDIS_URL`: one token bucket per signed-in user in Valkey, updated atomically by a Lua script using the server clock. If Valkey is down the API falls back to per-replica limits and `/ready` reports `"redis": "degraded"` (the replica stays in rotation). |
| Health | `/health`: process is up (liveness, no dependencies). `/ready`: graph loaded and the Chroma collection is reachable and non-empty, otherwise `503` with the failing check named. |
| Zero-downtime deploys | Rolling update with `maxUnavailable: 0`, readiness gating, `preStop` pause and a 30 s graceful uvicorn shutdown. |
| Backups | `scripts/chroma_backup.py export / verify / restore`: a portable dump (ids, documents, metadata, embeddings) that restores without re-embedding and across Chroma versions. |

### Which vector-store mode to use

* **Embedded (default, no `CHROMA_HOST`)**: the index is built into the image.
  Every replica has its own read-only copy, so there is no shared component to
  fail and scaling is just adding replicas. Updating the corpus means building
  and rolling out a new image. This is the most available option while the
  corpus stays small and changes with releases.
* **Shared Chroma server (`CHROMA_HOST`)**: what the compose and Kubernetes
  setups below use. The corpus can be re-seeded or extended without rebuilding
  the image and all replicas see the change at once. Open-source Chroma is a
  single node, so the server is the one stateful piece: it runs on a persistent
  volume, restarts quickly, and is backed up nightly. While it is down, replicas
  report not-ready and `/query` is unavailable.

## Option A: one machine with docker compose

Good for a single VM or a spare machine (any free-tier VM with 4 GB RAM or more works).

```bash
cp .env.example .env     # set OIDC_ISSUER, OIDC_AUDIENCE, GEMINI_API_KEY (and GROQ_API_KEY for fallback)
docker compose -f docker-compose.prod.yml up -d --build --wait
curl -fsS localhost:8080/ready
curl -fsS -X POST localhost:8080/query -H "Authorization: Bearer <access token from your identity provider>" \
  -H "Content-Type: application/json" -d '{"question":"How long do access tokens last?"}'
```

* Scale: `API_REPLICAS=4 docker compose -f docker-compose.prod.yml up -d --wait`.
  nginx re-resolves the replicas every 5 s and retries a request on another
  replica if one does not accept the connection within 1 s.
* Only nginx publishes a port (`HTTP_PORT`, default 8080). Chroma and Valkey are
  reachable only on the internal network. Put TLS in front (for example Caddy,
  or a free Cloudflare Tunnel) before exposing it to the internet.
* Upgrade: `git pull && docker compose -f docker-compose.prod.yml up -d --build --wait`.
  `seed-index` re-runs and updates the index in place.
* Containers run read-only, as a non-root user, with all capabilities dropped.

## Option B: Kubernetes

Manifests are plain kustomize in `deploy/k8s/base`; `deploy/k8s/overlays/ci` is
the small overlay CI deploys to a kind cluster. Free ways to run them: k3s on
one or more VMs, kind or minikube for testing.

```bash
# 1. Build and push the image somewhere your cluster can pull from (GHCR is free
#    for public images), then point kustomization.yaml `images:` at it.
docker build -t ghcr.io/<you>/eval-rag-agent:<tag> -f products/eval-rag/Dockerfile ../.. && docker push ghcr.io/<you>/eval-rag-agent:<tag>

# 2. Secrets (gitignored file):
cp deploy/k8s/base/secrets.env.example deploy/k8s/base/secrets.env && $EDITOR deploy/k8s/base/secrets.env

# 3. Deploy and wait.
kubectl apply -k deploy/k8s/base
kubectl -n eval-rag-agent wait --for=condition=complete job/seed-index --timeout=10m
kubectl -n eval-rag-agent rollout status deploy/api
```

What you get: namespace with the `restricted` Pod Security Standard; Chroma
StatefulSet with a 5 Gi volume; Valkey; the `seed-index` Job (deletes itself 10
minutes after finishing, so the next `kubectl apply -k` re-seeds); the API
Deployment (2 replicas, startup/liveness/readiness probes, spread across nodes,
PodDisruptionBudget, HPA 2 to 6 replicas at 70% CPU, which needs metrics-server,
included in k3s); NetworkPolicies so only API and job pods can reach Chroma and
Valkey; an Ingress (edit the host; add TLS with cert-manager and Let's Encrypt);
and the nightly backup CronJob.

Edit the Ingress host and the image in `kustomization.yaml` before applying.
On k3s, change `ingressClassName` to `traefik`.

## Security

* **Chroma and Valkey must stay private.** Neither has authentication here, and
  chromadb has unfixed server advisories, including remote code execution for
  anyone who can call the Chroma API (see `.pip-audit-baseline`). Compose
  publishes neither port; in Kubernetes the NetworkPolicies are the only barrier,
  so use a CNI that enforces them (Calico, Cilium; k3s does by default). Check:
  `kubectl -n eval-rag-agent run probe --rm -it --image=busybox:1.37 -- wget -qO- -T 3 http://chroma:8000/api/v2/heartbeat`
  must time out.
* **`/metrics` is internal.** nginx answers 404 and the Ingress routes only the
  public API paths; scrape the pods directly from inside the cluster.
* **Login is required.** Set `OIDC_ISSUER` and `OIDC_AUDIENCE`; the API refuses
  to start otherwise. `AUTH_MODE=dev` is for CI and local testing only.

## Backups and restore

The compose stack keeps the index in Postgres with pgvector (`VECTOR_BACKEND=pgvector`,
the compose default). Back up the database:

| Postgres (compose) | |
|---|---|
| Scheduled backup | cron: `15 2 * * * cd /srv/eval-rag-agent && deploy/backup.sh` (keeps the newest 14; `KEEP=` to change) |
| Backup now | `deploy/backup.sh`: `pg_dump` custom format to `backups/pg-<time>.dump`, checked with `pg_restore --list` before it counts |
| Restore | `deploy/restore.sh backups/pg-<time>.dump`: replaces every table in the dump in one transaction; replicas are not ready while the chunks table is missing and recover on their next probe |

With Chroma (the Kubernetes manifests today, or compose with `--profile chroma`)
the only state worth backing up is the Chroma data. (Valkey holds rate-limit
buckets, which are safe to lose. For this service the corpus in `docs/corpus` is
also in git, so the index can always be rebuilt with `build_index.py`; backups
matter once you add documents that are not in the repo, and they make recovery
take seconds instead of a re-embed.)

| | docker compose | Kubernetes |
|---|---|---|
| Scheduled backup | cron: `15 2 * * * cd /srv/eval-rag-agent && deploy/backup.sh` | CronJob `chroma-backup`, 02:15 UTC, keeps 14 |
| Backup now | `deploy/backup.sh` | `kubectl -n eval-rag-agent create job backup-now --from=cronjob/chroma-backup` |
| Restore | `deploy/restore.sh backups/<file> [--replace]` | `kubectl -n eval-rag-agent cp <file> <api-pod>:/tmp/b.jsonl.gz` then `kubectl -n eval-rag-agent exec <api-pod> -- python scripts/chroma_backup.py restore --in /tmp/b.jsonl.gz [--replace]` |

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
  answer again.

## Capacity and scaling

See [LOAD_TEST.md](LOAD_TEST.md) for measured numbers. In short: the API itself
is cheap (one CPU-bound embedding of the question per request); throughput is
set by the LLM provider's latency and rate limits. Two LLM calls are made per
`/query` (answer, then groundedness grade), so the free Gemini tier, not CPU,
is the first ceiling. Scale replicas for concurrency and availability, and raise
provider quotas for throughput.

## Configuration reference (deployment)

| Variable | Default | Purpose |
|---|---|---|
| `VECTOR_BACKEND` | `chroma` | `pgvector` serves the index from Postgres with the pgvector extension (replicas, failover, point-in-time backups). Build it with `python scripts/build_index.py` and the same settings. |
| `VECTOR_DATABASE_URL` | `DATABASE_URL` | Postgres for `VECTOR_BACKEND=pgvector`. |
| `CHROMA_HOST` / `CHROMA_PORT` / `CHROMA_SSL` | unset / `8000` / `false` | Use a shared Chroma server instead of the embedded index. |
| `CHROMA_AUTH_TOKEN` | unset | Sent as `Authorization: Bearer` (for an auth proxy in front of Chroma). |
| `REDIS_URL` | unset | Share rate limits across replicas, e.g. `redis://valkey:6379/0`. |
| `LLM_PROVIDER` | `gemini` | `fake` returns canned answers after `FAKE_LLM_LATENCY_S`. Load tests only. |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1` | Proxies whose `X-Forwarded-For` uvicorn trusts. `*` only when the API is reachable solely through the proxy (as in both setups here). |

## Runbook

| Symptom | Check | Fix |
|---|---|---|
| All replicas not ready, `vector_index: failed` | `kubectl -n eval-rag-agent get pods -l app.kubernetes.io/name=chroma`, Chroma logs | Restart Chroma; if the volume is lost, restore the latest backup (or re-run `seed-index`). |
| `/ready` shows `redis: degraded` | Valkey pod/container | Restart Valkey. The API keeps serving with per-replica limits meanwhile. |
| Many `504` from `/query` | LLM provider status, `LLM_TIMEOUT_S` | Provider is slow or rate limiting; Groq fallback needs `GROQ_API_KEY`. |
| Many `429` | Per-key budget (`RATE_LIMIT_PER_MINUTE`) | Raise the limit or issue the caller a separate key. |
| Pods restart in a loop | `kubectl describe pod`, OOMKilled? | Raise the memory limit (the embedding model needs about 1 GiB). |
