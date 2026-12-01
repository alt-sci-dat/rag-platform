import pytest

from rag.config import get_settings
from ragplatform.http import RateLimiter, retry_after_header


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_rate_limiter_bursts_then_refills():
    clock = _Clock()
    rl = RateLimiter(60, clock=clock)  # 1 token / second, burst 60
    for _ in range(60):
        assert rl.acquire("a") == 0.0
    wait = rl.acquire("a")
    assert wait == pytest.approx(1.0)
    clock.t += 1.0
    assert rl.acquire("a") == 0.0


def test_rate_limiter_disabled_at_zero():
    rl = RateLimiter(0)
    assert not rl.enabled
    assert all(rl.acquire("a") == 0.0 for _ in range(1000))


def test_rate_limiter_bounds_memory():
    clock = _Clock()
    rl = RateLimiter(5, clock=clock, max_tracked=10)
    for i in range(100):
        rl.acquire(f"caller-{i}")
        clock.t += 0.001
    assert len(rl._buckets) <= 10


def test_retry_after_header_rounds_up():
    assert retry_after_header(0.2) == "1"
    assert retry_after_header(2.1) == "3"


def test_hardening_settings(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("AUTH_MODE", " OIDC ")
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.example.com/")
    monkeypatch.setenv("OIDC_AUDIENCE", "api://rag")
    monkeypatch.setenv("OIDC_ROLES_CLAIM", "realm_access.roles")
    monkeypatch.setenv("AUTH_ADMIN_ROLES", "rag-admin, ops")
    monkeypatch.setenv("AUTH_USER_ROLES", "rag-user")
    s = get_settings()
    assert s.rate_limit_per_minute == 0
    assert s.auth.mode == "oidc"
    assert s.auth.issuer == "https://idp.example.com/"
    assert s.auth.audience == "api://rag"
    assert s.auth.algorithms == ("RS256",)
    assert s.auth.roles_claim == "realm_access.roles"
    assert s.auth.admin_roles == ("rag-admin", "ops")
    assert s.auth.user_roles == ("rag-user",)


@pytest.mark.parametrize(
    "name,value",
    [("AUTH_LEEWAY_S", "-1"), ("REQUEST_TIMEOUT_S", "0"), ("MAX_REQUEST_BYTES", "-1")],
)
def test_invalid_hardening_settings_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        get_settings()
