"""Unit tests for bearer-token authentication and role mapping.

OIDC tests sign tokens with a throwaway RSA key and serve its JWKS (and the
discovery document) from a local HTTP server, so the real PyJWKClient path runs.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from ragplatform.identity import (
    ANONYMOUS,
    ROLE_ADMIN,
    ROLE_USER,
    AuthConfig,
    AuthConfigError,
    Authenticator,
    AuthError,
    Principal,
    map_roles,
    mint_dev_token,
    run_cli,
)

AUD = "api://rag-test"
SECRET = "s" * 40


def _rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def idp():
    """A minimal OIDC provider: discovery doc + JWKS for one RSA signing key."""
    key = _rsa_key()
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid="k1", use="sig", alg="RS256")
    state = {"jwks_hits": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/.well-known/openid-configuration":
                body = {"issuer": issuer, "jwks_uri": issuer + "/jwks"}
            elif self.path == "/jwks":
                state["jwks_hits"] += 1
                body = {"keys": [jwk]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    issuer = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def sign(claims=None, *, signing_key=key, kid="k1", alg="RS256", **overrides):
        now = int(time.time())
        payload = {"iss": issuer, "aud": AUD, "sub": "alice", "iat": now, "exp": now + 300}
        payload.update(claims or {})
        payload.update(overrides)
        payload = {k: v for k, v in payload.items() if v is not None}
        return jwt.encode(payload, signing_key, algorithm=alg, headers={"kid": kid})

    yield {"issuer": issuer, "sign": sign, "state": state}
    server.shutdown()


def _oidc(idp, **overrides):
    cfg = AuthConfig(mode="oidc", issuer=idp["issuer"], audience=AUD)
    return Authenticator(AuthConfig(**{**cfg.__dict__, **overrides}))


# --- configuration -----------------------------------------------------------


@pytest.mark.parametrize(
    "cfg",
    [
        AuthConfig(mode="bogus"),
        AuthConfig(mode="oidc"),  # no issuer
        AuthConfig(mode="oidc", issuer="https://idp"),  # no audience
        AuthConfig(mode="oidc", issuer="https://idp", audience="a", algorithms=("HS256",)),
        AuthConfig(mode="oidc", issuer="https://idp", audience="a", algorithms=("none",)),
        AuthConfig(mode="oidc", issuer="https://idp", audience="a", algorithms=()),
        AuthConfig(mode="dev", dev_secret="short"),
    ],
)
def test_unsafe_configs_are_rejected(cfg):
    with pytest.raises(AuthConfigError):
        Authenticator(cfg)


def test_none_mode_is_anonymous_user():
    p = Authenticator(AuthConfig(mode="none")).authenticate(None)
    assert p == ANONYMOUS
    assert p.has_role(ROLE_USER) and not p.is_admin


# --- OIDC ----------------------------------------------------------------------


def test_oidc_valid_token_via_discovery(idp):
    auth = _oidc(idp)
    p = auth.authenticate(idp["sign"]({"preferred_username": "alice@corp", "roles": ["admin"]}))
    assert p.subject == "alice"
    assert p.issuer == idp["issuer"]
    assert p.name == "alice@corp"
    assert p.roles == {ROLE_ADMIN, ROLE_USER}


def test_oidc_keys_are_cached(idp):
    auth = _oidc(idp)
    before = idp["state"]["jwks_hits"]
    for _ in range(5):
        auth.authenticate(idp["sign"]())
    assert idp["state"]["jwks_hits"] - before == 1


def test_oidc_explicit_jwks_url(idp):
    auth = _oidc(idp, jwks_url=idp["issuer"] + "/jwks")
    assert auth.authenticate(idp["sign"]()).subject == "alice"


@pytest.mark.parametrize(
    "overrides",
    [
        {"aud": "some-other-app"},
        {"iss": "https://evil.example.com"},
        {"exp": int(time.time()) - 3600},
        {"nbf": int(time.time()) + 3600},
        {"sub": None},
        {"exp": None},
    ],
)
def test_oidc_rejects_bad_claims(idp, overrides):
    with pytest.raises(AuthError) as e:
        _oidc(idp).authenticate(idp["sign"](**overrides))
    assert e.value.status == 401


def test_oidc_rejects_wrong_signing_key(idp):
    forged = idp["sign"](signing_key=_rsa_key())
    with pytest.raises(AuthError) as e:
        _oidc(idp).authenticate(forged)
    assert e.value.status == 401


def test_oidc_rejects_unknown_kid(idp):
    with pytest.raises(AuthError) as e:
        _oidc(idp).authenticate(idp["sign"](kid="nope"))
    assert e.value.status == 401


def test_oidc_rejects_hs256_token_signed_with_public_material(idp):
    # Algorithm-confusion attempt: an HS256 token must never be accepted in oidc mode.
    token = jwt.encode(
        {"iss": idp["issuer"], "aud": AUD, "sub": "mallory", "exp": int(time.time()) + 60},
        "x" * 40,
        algorithm="HS256",
        headers={"kid": "k1"},
    )
    with pytest.raises(AuthError) as e:
        _oidc(idp).authenticate(token)
    assert e.value.status == 401


@pytest.mark.parametrize("token", [None, "", "not-a-jwt", "a.b.c"])
def test_oidc_rejects_missing_or_garbage(idp, token):
    with pytest.raises(AuthError) as e:
        _oidc(idp).authenticate(token)
    assert e.value.status == 401


def test_oidc_unreachable_idp_is_503():
    auth = Authenticator(AuthConfig(mode="oidc", issuer="http://127.0.0.1:9", audience=AUD))
    with pytest.raises(AuthError) as e:
        auth.authenticate("a.b.c")
    assert e.value.status == 503


def test_oidc_nested_roles_claim(idp):
    auth = _oidc(idp, roles_claim="realm_access.roles", admin_roles=("rag-admin",))
    p = auth.authenticate(idp["sign"]({"realm_access": {"roles": ["rag-admin"]}}))
    assert p.is_admin


# --- dev mode ------------------------------------------------------------------


def test_dev_mint_and_verify_roundtrip():
    cfg = AuthConfig(mode="dev", dev_secret=SECRET)
    token = mint_dev_token(cfg, "bob", ["admin"], name="Bob")
    p = Authenticator(cfg).authenticate(token)
    assert (p.subject, p.name, p.is_admin) == ("bob", "Bob", True)


def test_dev_mint_honours_nested_roles_claim():
    cfg = AuthConfig(mode="dev", dev_secret=SECRET, roles_claim="realm_access.roles")
    assert Authenticator(cfg).authenticate(mint_dev_token(cfg, "bob", ["admin"])).is_admin


def test_dev_rejects_other_secret_and_expired():
    cfg = AuthConfig(mode="dev", dev_secret=SECRET)
    other = AuthConfig(mode="dev", dev_secret="t" * 40)
    with pytest.raises(AuthError):
        Authenticator(cfg).authenticate(mint_dev_token(other, "bob"))
    with pytest.raises(AuthError) as e:
        Authenticator(cfg).authenticate(mint_dev_token(cfg, "bob", ttl_s=-120))
    assert e.value.detail == "Token has expired"


def test_mint_refused_outside_dev_mode():
    with pytest.raises(AuthConfigError):
        mint_dev_token(AuthConfig(mode="none"), "bob")


def test_cli_mint(capsys):
    cfg = AuthConfig(mode="dev", dev_secret=SECRET)
    assert run_cli(["mint", "--sub", "carol", "--role", "admin"], cfg) == 0
    token = capsys.readouterr().out.strip()
    assert Authenticator(cfg).authenticate(token).subject == "carol"
    assert run_cli(["mint", "--sub", "carol"], AuthConfig(mode="none")) == 2


# --- roles and identity -----------------------------------------------------------


def test_role_mapping():
    open_cfg = AuthConfig(mode="none")
    assert map_roles(set(), open_cfg) == {ROLE_USER}
    assert map_roles({"admin"}, open_cfg) == {ROLE_ADMIN, ROLE_USER}
    gated = AuthConfig(mode="none", user_roles=("rag-user",), admin_roles=("rag-admin",))
    assert map_roles(set(), gated) == frozenset()
    assert map_roles({"rag-user"}, gated) == {ROLE_USER}
    assert map_roles({"rag-admin"}, gated) == {ROLE_ADMIN, ROLE_USER}
    assert map_roles({"admin"}, gated) == frozenset()


def test_space_separated_roles_claim():
    cfg = AuthConfig(mode="dev", dev_secret=SECRET, roles_claim="scp", admin_roles=("rag.admin",))
    token = jwt.encode(
        {
            "iss": cfg.effective_issuer,
            "aud": cfg.effective_audience,
            "sub": "dave",
            "exp": int(time.time()) + 60,
            "scp": "rag.read rag.admin",
        },
        SECRET,
        algorithm="HS256",
    )
    assert Authenticator(cfg).authenticate(token).is_admin


def test_principal_id_is_stable_and_scoped_by_issuer():
    a = Principal(subject="alice", issuer="https://idp-a")
    assert a.id == Principal(subject="alice", issuer="https://idp-a").id
    assert a.id != Principal(subject="alice", issuer="https://idp-b").id
    assert a.id.startswith("u_") and len(a.id) == 34 and a.id[2:].isalnum()


def _load_locustfile():
    import importlib.util
    import sys
    import types
    from pathlib import Path

    stub = types.SimpleNamespace(
        HttpUser=object, between=lambda *a: None, task=lambda *a: (lambda f: f)
    )
    sys.modules.setdefault("locust", stub)
    path = Path(__file__).resolve().parents[1] / "loadtest" / "locustfile.py"
    spec = importlib.util.spec_from_file_location("docchat_locustfile", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_loadtest_dev_tokens_are_accepted_by_the_api():
    """The load test signs its own dev tokens with the stdlib; they must verify here."""
    from ragplatform.identity import AuthConfig, Authenticator

    secret = "s" * 40
    lf = _load_locustfile()
    principal = Authenticator(AuthConfig(mode="dev", dev_secret=secret)).authenticate(
        lf.dev_token("loadtest-1", secret)
    )
    assert principal.subject == "loadtest-1"
    assert principal.has_role("user")
