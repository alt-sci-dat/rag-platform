# Load test

How DocChat behaves under concurrent users, measured with
[locust](https://locust.io) against the production compose stack
(`docker-compose.prod.yml`: nginx → N API replicas → shared Chroma + Valkey).

## How to run it

CI runs it on every change to the deployment (`.github/workflows/doc-chat-deploy.yml`,
job "Compose stack, failover, backup drill and load test"); results appear in
the job summary and as the `load-test-results` artifact (locust CSV and HTML
reports, `docker stats` samples). Run it manually with other settings from the
Actions tab ("Run workflow": users, duration, simulated LLM latency).

Locally:

```bash
secret=$(openssl rand -hex 32)
printf 'AUTH_MODE=dev\nDEV_JWT_SECRET=%s\nGROQ_API_KEY=unused\nLLM_PROVIDER=fake\nFAKE_LLM_LATENCY_S=1.0\nLLM_MIN_INTERVAL_S=0\nRATE_LIMIT_PER_MINUTE=1000000\n' "$secret" > .env
API_REPLICAS=3 docker compose -f docker-compose.prod.yml up -d --build --wait
# Each simulated user signs its own dev token with the same secret, so each is a separate user.
docker run --rm --network docchat_backend -e LOADTEST_DEV_JWT_SECRET="$secret" \
  -v "$PWD/loadtest:/mnt/locust:ro" locustio/locust:2.37.0 \
  -f /mnt/locust/locustfile.py --host http://proxy:8080 --headless -u 60 -r 10 -t 2m
```

`LLM_PROVIDER=fake` replaces the Groq call with a 1.0 s sleep and a canned
answer, so the test measures DocChat itself (upload parsing and embedding,
retrieval, Chroma, Valkey, nginx) without spending Groq quota. Real Groq
latency varies; set `FAKE_LLM_LATENCY_S` to what you observe.

## Workload

Each simulated user uploads a 3-page PDF into its own session, then loops:
ask one of 6 questions (weight 10) or call `/ready` (weight 1), waiting 1 to 3 s
between requests. Sessions are reset when the user stops.

## Reference run (2026-12-01, GitHub-hosted `ubuntu-latest` runner, 4 vCPU / 16 GB)

60 users, 2 minutes per run, fake LLM 1.0 s per `/chat`.

| replicas | endpoint | requests | failures | req/s | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|---|
| 1 | POST /upload | 60 | 0 | 0.5 | 8200 | 9600 | 9900 | 9865 |
| 1 | POST /chat | 2799 | 0 | 23.3 | 3 | 1000 | 3400 | 5577 |
| 1 | GET /ready | 271 | 0 | 2.3 | 4 | 7 | 1000 | 2461 |
| 3 | POST /upload | 60 | 0 | 0.5 | 1300 | 2000 | 2200 | 2171 |
| 3 | POST /chat | 3016 | 0 | 25.1 | 3 | 1000 | 1200 | 1518 |
| 3 | GET /ready | 293 | 0 | 2.4 | 4 | 6 | 44 | 70 |

Zero failed requests in both runs. In the same CI job, before the load test:
upload on one replica and chat on another worked, history was shared through
Valkey, a 5/minute key limit allowed exactly 5 of 8 requests across 2 replicas,
stopping a replica mid-traffic caused no failed requests, and a backup,
collection loss (`/ready` 503) and restore (`/ready` 200, answers cite the
restored PDF) drill passed.

## What the numbers say

* **Uploads are the CPU-heavy path and scale with replicas.** Parsing and
  embedding PDFs with MiniLM on CPU took 8.2 s at the median with one replica
  while 60 uploads arrived together, and 1.3 s with three (6x faster).
* **Chat latency is the LLM's.** A cache miss costs the LLM call (1.0 s here)
  plus a few milliseconds for retrieval. The p50 of 3 ms is the answer cache:
  each user repeats 6 questions, so most requests are hits. Real traffic repeats
  less, so expect most requests near the LLM's latency.
* **Tail latency improves with replicas.** With one replica, `/chat` p99 was
  3.4 s and even `/ready` p99 reached 1 s, because uploads saturated the CPU
  that the event loop and embedding share. Three replicas brought `/chat` p99
  to 1.2 s and `/ready` p99 to 44 ms.
* **Throughput is bounded by think time here, not the service.** 60 users at
  1 to 3 s think time generate about 25 req/s, and both setups served all of it.
  The real ceiling in production is Groq: the free tier caps requests per
  minute per model, and `LLM_MIN_INTERVAL_S` (default 2 s) paces each
  process to at most 0.5 LLM calls per second. Raise provider quotas for
  throughput; add replicas for upload capacity, tail latency and availability.

## Sizing guidance

* Budget about 1 vCPU and 1.5 GiB per replica (MiniLM plus a large PDF in
  memory). Two replicas is the minimum for availability.
* Add a replica per few concurrent uploads you expect; chat-only traffic needs
  very little CPU.
* Chroma and Valkey were not the bottleneck at this load; watch Chroma's
  memory as the number of stored chunks grows.
