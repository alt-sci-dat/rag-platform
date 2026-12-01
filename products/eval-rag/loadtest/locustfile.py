"""Load test for the /query API.

    locust -f loadtest/locustfile.py --host http://localhost:8080 \
        --headless -u 40 -r 4 -t 3m --csv results/query

Set LOADTEST_TOKEN to a bearer token for the target (with AUTH_MODE=dev:
`python -m rag.auth mint --sub loadtest --ttl 7200`). Run the target with LLM_PROVIDER=fake
(and FAKE_LLM_LATENCY_S set to your provider's typical latency) to measure the
service itself without spending LLM quota; see docs/LOAD_TEST.md.
"""

import os
import random

from locust import HttpUser, between, task

TOKEN = os.getenv("LOADTEST_TOKEN", "")

QUESTIONS = [
    "How long do access tokens last?",
    "How do I rotate an API key?",
    "What happens when a payment fails?",
    "How are invoices generated?",
    "Which regions can I deploy to?",
    "How do I roll back a deployment?",
    "Can I get a refund for an annual plan?",
    "What is the rate limit for the API?",
    "How do I enable single sign-on?",
    "What is the capital of France?",  # off-corpus: exercises the guardrail path
]


class QueryUser(HttpUser):
    # Think time between requests, like a person reading an answer.
    wait_time = between(1, 3)

    def on_start(self):
        self.client.headers.update({"Authorization": f"Bearer {TOKEN}"})

    @task(10)
    def query(self):
        with self.client.post(
            "/query", json={"question": random.choice(QUESTIONS)}, name="POST /query",
            catch_response=True,
        ) as r:
            if r.status_code == 200 and "answer" not in r.json():
                r.failure("no answer in response")

    @task(1)
    def ready(self):
        self.client.get("/ready", name="GET /ready")
