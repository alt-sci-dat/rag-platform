# Load test

`loadtest/locustfile.py` runs in CI (`.github/workflows/eval-rag-deploy.yml`, job
"Compose stack, failover, backup drill and load test") against the production
compose stack: nginx, `API_REPLICAS` API containers, one Chroma server and one
Valkey. Results appear in the job summary and as the `load-test-results`
artifact (locust CSV and HTML, `docker stats` samples). Run it with other
settings from the Actions tab ("Run workflow": users, duration, simulated LLM
latency).

`LLM_PROVIDER=fake` replaces each LLM call with a fixed sleep and a canned
answer, so the test measures this service (retrieval, embedding, Chroma,
Valkey, auth, nginx) without spending provider quota. A `/query` makes two LLM
calls (answer, then groundedness grade).

## Workload

Every simulated user sends the same test bearer token (rate limit raised for the run) and loops: `POST /query` with
one of the sample questions (weight 10) or `GET /ready` (weight 1), waiting 1
to 3 s between requests, like a person reading answers.

## Reference run (2026-12-01, GitHub-hosted `ubuntu-latest` runner)

60 users, 2 minutes per run, fake LLM 0.8 s per call (1.6 s per `/query`).

| replicas | endpoint | requests | failures | req/s | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|---|
| 1 | POST /query | 1824 | 0 | 15.3 | 1600 | 1700 | 1900 | 1944 |
| 1 | GET /ready | 202 | 0 | 1.7 | 6 | 29 | 86 | 201 |
| 3 | POST /query | 1842 | 0 | 15.5 | 1600 | 1600 | 1700 | 1867 |
| 3 | GET /ready | 181 | 0 | 1.5 | 6 | 11 | 43 | 63 |

Zero failed requests in both runs. In the same CI job, before the load test:
unauthenticated requests got 401, a shared 5/minute per-user limit allowed
exactly 5 requests across 2 replicas, stopping a replica mid-traffic caused no
failed requests, and a backup, index loss (`/ready` 503) and restore (`/ready`
200) drill passed.

## What the numbers say

* **The service adds almost nothing on top of the LLM.** p50 is 1600 ms, which
  is exactly the two simulated LLM calls; retrieval, auth, rate limiting and
  the proxy fit in the rounding. p99 drops from 1900 to 1700 ms with 3 replicas.
* **This run did not find the ceiling.** 60 users with 1-3 s think time offer
  about 16 requests/s, and both runs served all of it, so throughput is the
  same at 1 and 3 replicas. One replica on this runner is enough for this
  load; to find the limit, raise `users` (for example 200, 400) in a manual run
  and watch where p95 and failures climb.
* **In production the LLM provider is the limit, not this service.** Each
  `/query` makes two provider calls, so capacity is roughly half the
  provider's requests-per-minute quota. Free tiers (Gemini, Groq) allow far
  less than 15 queries/s; size `RATE_LIMIT_PER_MINUTE` and the plan to that.
