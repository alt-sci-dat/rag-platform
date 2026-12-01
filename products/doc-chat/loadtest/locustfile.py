"""Load test for DocChat: each simulated user signs in as its own user, uploads
a small PDF, then asks questions about it.

    locust -f loadtest/locustfile.py --host http://localhost:8080 \
        --headless -u 40 -r 4 -t 3m --csv results/docchat

Auth: against a target in AUTH_MODE=dev, set LOADTEST_DEV_JWT_SECRET to its
DEV_JWT_SECRET and every simulated user gets its own HS256 token (signed here
with the stdlib, so the stock image needs no extra packages). Otherwise set
LOADTEST_TOKEN to one bearer token, shared by all simulated users.
Run the target with LLM_PROVIDER=fake,
FAKE_LLM_LATENCY_S set to your provider's typical latency and LLM_MIN_INTERVAL_S=0,
to measure the service itself without spending Groq quota (docs/LOAD_TEST.md).
The PDF is generated in plain Python, so the stock locustio/locust image runs it.
"""

import base64
import hashlib
import hmac
import json
import os
import random
import time
import uuid

from locust import HttpUser, between, task

DEV_JWT_SECRET = os.getenv("LOADTEST_DEV_JWT_SECRET", "")
TOKEN = os.getenv("LOADTEST_TOKEN", "")
# Must match app.auth.DEV_ISSUER / DEV_AUDIENCE.
DEV_ISSUER = "urn:dev-auth"
DEV_AUDIENCE = "dev-api"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def dev_token(subject: str, secret: str, ttl_s: int = 3600) -> str:
    """An HS256 token accepted by the API in AUTH_MODE=dev."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    claims = {"iss": DEV_ISSUER, "aud": DEV_AUDIENCE, "sub": subject,
              "iat": now, "nbf": now, "exp": now + ttl_s}
    signing_input = (_b64(json.dumps(header, separators=(",", ":")).encode()) + "."
                     + _b64(json.dumps(claims, separators=(",", ":")).encode()))
    sig = hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest()
    return signing_input + "." + _b64(sig)

FACTS = [
    "The repo rate is 6.50 percent and was last changed in February.",
    "Invoices are generated on the first business day of every month.",
    "Refunds for annual plans are prorated by the number of unused months.",
    "Access tokens expire after 60 minutes and refresh tokens after 30 days.",
    "Deployments can be rolled back from the releases page within 7 days.",
    "Support is available on weekdays from 9 AM to 6 PM Central European Time.",
]
QUESTIONS = [
    "What is the repo rate?",
    "When are invoices generated?",
    "How are annual plan refunds calculated?",
    "How long do access tokens last?",
    "How do I roll back a deployment?",
    "When is support available?",
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: int = 3) -> bytes:
    """A minimal valid PDF with one Helvetica text block per page."""
    objects: list[bytes] = []
    page_ids = []
    font_id = 3
    for p in range(pages):
        lines = random.sample(FACTS, len(FACTS)) * 3
        ops = ["BT", "/F1 10 Tf", "12 TL", "50 780 Td"]
        ops += [f"({_escape(line)}) Tj T*" for line in lines]
        ops.append("ET")
        stream = "\n".join(ops).encode()
        content_id = 4 + 2 * p
        page_id = content_id + 1
        page_ids.append(page_id)
        objects.append((content_id, b"<< /Length %d >>\nstream\n" % len(stream) + stream
                        + b"\nendstream"))
        objects.append((page_id, (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode()))
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects += [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode()),
        (font_id, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]
    objects.sort()
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for num, body in objects:
        offsets[num] = len(out)
        out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
    xref = len(out)
    size = max(offsets) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for num in range(1, size):
        out += b"%010d 00000 n \n" % offsets[num]
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref)
    return bytes(out)


PDF = make_pdf()


class DocChatUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        token = dev_token(f"loadtest-{uuid.uuid4().hex}", DEV_JWT_SECRET) if DEV_JWT_SECRET else TOKEN
        self.client.headers.update({"Authorization": f"Bearer {token}"})
        self.client.post(
            "/upload",
            files=[("files", ("handbook.pdf", PDF, "application/pdf"))],
            name="POST /upload",
        )

    def on_stop(self):
        self.client.post("/reset", name="POST /reset")

    @task(10)
    def chat(self):
        # Mostly new questions; repeats exercise the shared answer cache.
        with self.client.post(
            "/chat", json={"question": random.choice(QUESTIONS)},
            name="POST /chat", catch_response=True,
        ) as r:
            if r.status_code == 200 and not r.json().get("citations"):
                r.failure("answer has no citations")

    @task(1)
    def ready(self):
        self.client.get("/ready", name="GET /ready")
