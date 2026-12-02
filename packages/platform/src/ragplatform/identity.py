"""Per-user authentication (JWT bearer tokens) and role-based access control.

Callers send ``Authorization: Bearer <access token>``. Three modes (``AUTH_MODE``):

``oidc`` (default, production)
    Tokens are issued by an OpenID Connect provider (Microsoft Entra ID, Okta,
    Keycloak, Auth0, Google, ...). Signatures are checked against the provider's
    JWKS, discovered from ``OIDC_ISSUER`` (or set ``OIDC_JWKS_URL``) and cached.
    ``iss``, ``aud``, ``exp`` and ``nbf`` are enforced; only asymmetric
    algorithms are accepted.

``dev``
    Tokens are HS256-signed with ``DEV_JWT_SECRET``. Mint one with the product's
    command, e.g. ``python -m app.auth mint --sub alice --role admin``. For local
    development and CI, never for a shared deployment.

``none``
    No authentication: every caller is the same anonymous user (role ``user``).
    Local development only.

Roles come from a claim in the token (``OIDC_ROLES_CLAIM``, default ``roles``;
dotted paths such as ``realm_access.roles`` work for Keycloak). Values listed in
``AUTH_ADMIN_ROLES`` grant ``admin`` (which includes ``user``). If
``AUTH_USER_ROLES`` is set, a token needs one of those (or an admin role) to get
``user``; otherwise every valid token is a ``user``.

This module has no web-framework imports so it can be unit-tested directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import jwt
from jwt import PyJWKClient

ROLE_ADMIN = "admin"
ROLE_USER = "user"
AUTH_MODES = ("oidc", "dev", "none")
DEV_ISSUER = "urn:dev-auth"
DEV_AUDIENCE = "dev-api"
_MIN_DEV_SECRET = 32
_NETWORK_TIMEOUT_S = 5
DEFAULT_TENANT = "default"
# Tenant ids end up in storage keys, collection names and log lines.
_VALID_TENANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class AuthConfigError(ValueError):
    """The auth settings are unsafe or incomplete; the service must not start."""


class AuthError(Exception):
    """A request failed authentication (401), authorization (403) or the IdP is down (503)."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail

    @property
    def headers(self) -> dict[str, str]:
        if self.status == 401:
            return {"WWW-Authenticate": 'Bearer error="invalid_token"'}
        if self.status == 403:
            return {"WWW-Authenticate": 'Bearer error="insufficient_scope"'}
        return {}


@dataclass(frozen=True)
class Principal:
    """The authenticated caller."""

    subject: str
    issuer: str
    roles: frozenset[str] = field(default_factory=frozenset)
    name: str = ""
    # The client organisation the caller belongs to (see AuthConfig.tenant_claim).
    tenant_id: str = DEFAULT_TENANT

    @property
    def id(self) -> str:
        """Stable, opaque owner id: safe in storage keys, log lines and chunk ids.

        ``sub`` is only unique per issuer, so both go into the hash.
        """
        digest = hashlib.sha256(f"{self.issuer}\x00{self.subject}".encode()).hexdigest()
        return "u_" + digest[:32]

    @property
    def is_admin(self) -> bool:
        return ROLE_ADMIN in self.roles

    def has_role(self, role: str) -> bool:
        return role in self.roles


ANONYMOUS = Principal(subject="anonymous", issuer="none", roles=frozenset({ROLE_USER}))


@dataclass(frozen=True)
class AuthConfig:
    mode: str = "oidc"
    issuer: str = ""
    audience: str = ""
    jwks_url: str = ""
    algorithms: tuple[str, ...] = ("RS256",)
    roles_claim: str = "roles"
    admin_roles: tuple[str, ...] = (ROLE_ADMIN,)
    user_roles: tuple[str, ...] = ()
    dev_secret: str = ""
    leeway_s: int = 30
    jwks_cache_s: int = 300
    # Claim naming the caller's tenant (organisation), e.g. "tid" (Entra ID),
    # "org_id", or a dotted path. Empty: every caller is in ``default_tenant``
    # (a single-client install).
    tenant_claim: str = ""
    default_tenant: str = DEFAULT_TENANT

    @property
    def effective_issuer(self) -> str:
        return self.issuer or (DEV_ISSUER if self.mode == "dev" else "")

    @property
    def effective_audience(self) -> str:
        return self.audience or (DEV_AUDIENCE if self.mode == "dev" else "")

    def validate(self) -> None:
        if self.mode not in AUTH_MODES:
            raise AuthConfigError(f"AUTH_MODE must be one of {', '.join(AUTH_MODES)}")
        if self.mode == "oidc":
            if not self.issuer:
                raise AuthConfigError("AUTH_MODE=oidc needs OIDC_ISSUER")
            if not self.audience:
                # Without an audience check, a token minted for any other app
                # registered at the same IdP would be accepted here.
                raise AuthConfigError("AUTH_MODE=oidc needs OIDC_AUDIENCE")
            if not self.algorithms:
                raise AuthConfigError("OIDC_ALGORITHMS must not be empty")
            weak = [a for a in self.algorithms if a.upper().startswith("HS") or a == "none"]
            if weak:
                raise AuthConfigError(
                    f"OIDC_ALGORITHMS must be asymmetric (RS*/PS*/ES*/EdDSA), got {weak}"
                )
        if not _VALID_TENANT.match(self.default_tenant):
            raise AuthConfigError(
                "DEFAULT_TENANT must be 1-64 letters, digits, '.', '_' or '-'"
            )
        if self.mode == "dev" and len(self.dev_secret) < _MIN_DEV_SECRET:
            raise AuthConfigError(
                f"AUTH_MODE=dev needs DEV_JWT_SECRET of at least {_MIN_DEV_SECRET} characters"
            )


def _claim(claims: dict, path: str):
    value = claims
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _as_set(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        # Space- or comma-separated, like the OAuth "scope" claim.
        return {v for v in value.replace(",", " ").split() if v}
    if isinstance(value, Iterable):
        return {str(v) for v in value if v is not None}
    return set()


def map_roles(token_roles: set[str], config: AuthConfig) -> frozenset[str]:
    roles: set[str] = set()
    if token_roles & set(config.admin_roles):
        roles |= {ROLE_ADMIN, ROLE_USER}
    elif not config.user_roles or token_roles & set(config.user_roles):
        roles.add(ROLE_USER)
    return frozenset(roles)


class Authenticator:
    """Turns a bearer token into a :class:`Principal`, or raises :class:`AuthError`."""

    def __init__(self, config: AuthConfig, *, jwk_client: PyJWKClient | None = None):
        config.validate()
        self.config = config
        self._jwk_client = jwk_client
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        return self.config.mode

    def authenticate(self, token: str | None) -> Principal:
        if self.config.mode == "none":
            return replace(ANONYMOUS, tenant_id=self.config.default_tenant)
        if not token:
            raise AuthError(401, "Missing bearer token")
        key = self._signing_key(token)
        algorithms = ["HS256"] if self.config.mode == "dev" else list(self.config.algorithms)
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=algorithms,
                audience=self.config.effective_audience,
                issuer=self.config.effective_issuer,
                leeway=self.config.leeway_s,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.ExpiredSignatureError:
            raise AuthError(401, "Token has expired") from None
        except jwt.InvalidTokenError:
            raise AuthError(401, "Invalid token") from None
        token_roles = _as_set(_claim(claims, self.config.roles_claim))
        name = next(
            (
                str(claims[k])
                for k in ("preferred_username", "email", "upn", "name")
                if claims.get(k)
            ),
            "",
        )
        return Principal(
            subject=str(claims["sub"]),
            issuer=str(claims["iss"]),
            roles=map_roles(token_roles, self.config),
            name=name,
            tenant_id=self._tenant(claims),
        )

    def _tenant(self, claims: dict) -> str:
        if not self.config.tenant_claim:
            return self.config.default_tenant
        value = _claim(claims, self.config.tenant_claim)
        if value is None or value == "":
            # Fail closed: a token without an organisation must not land in a shared one.
            raise AuthError(403, "Token has no tenant")
        tenant = str(value)
        if not _VALID_TENANT.match(tenant):
            raise AuthError(403, "Token tenant is not a valid tenant id")
        return tenant

    def _signing_key(self, token: str):
        if self.config.mode == "dev":
            return self.config.dev_secret
        try:
            return self._client().get_signing_key_from_jwt(token).key
        except jwt.PyJWKClientConnectionError:
            raise AuthError(503, "Identity provider unavailable") from None
        except (jwt.PyJWKClientError, jwt.DecodeError):
            # Unknown kid, malformed header, or a JWKS without a usable key.
            raise AuthError(401, "Invalid token") from None

    def _client(self) -> PyJWKClient:
        if self._jwk_client is None:
            with self._lock:
                if self._jwk_client is None:
                    url = self.config.jwks_url or self._discover_jwks_url()
                    self._jwk_client = PyJWKClient(
                        url,
                        cache_keys=True,
                        lifespan=self.config.jwks_cache_s,
                        timeout=_NETWORK_TIMEOUT_S,
                    )
        return self._jwk_client

    def _discover_jwks_url(self) -> str:
        url = self.config.issuer.rstrip("/") + "/.well-known/openid-configuration"
        try:
            with urllib.request.urlopen(url, timeout=_NETWORK_TIMEOUT_S) as resp:  # noqa: S310
                doc = json.load(resp)
        except Exception:
            raise AuthError(503, "Identity provider unavailable") from None
        if doc.get("issuer", "").rstrip("/") != self.config.issuer.rstrip("/"):
            raise AuthError(503, "Identity provider metadata does not match OIDC_ISSUER")
        jwks_uri = doc.get("jwks_uri")
        if not jwks_uri:
            raise AuthError(503, "Identity provider metadata has no jwks_uri")
        return jwks_uri


def mint_dev_token(
    config: AuthConfig,
    subject: str,
    roles: Iterable[str] = (),
    *,
    name: str = "",
    ttl_s: int = 3600,
    tenant: str = "",
) -> str:
    """Create an HS256 token accepted in ``dev`` mode."""
    if config.mode != "dev":
        raise AuthConfigError("Dev tokens can only be minted when AUTH_MODE=dev")
    config.validate()
    now = int(time.time())
    claims: dict = {
        "iss": config.effective_issuer,
        "aud": config.effective_audience,
        "sub": subject,
        "iat": now,
        "nbf": now,
        "exp": now + ttl_s,
    }
    if name:
        claims["preferred_username"] = name
    role_list = list(roles)
    if role_list:
        # Write the roles where the authenticator reads them (dotted claim paths nest).
        parts = config.roles_claim.split(".")
        target = claims
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = role_list
    if tenant:
        parts = (config.tenant_claim or "tenant").split(".")
        target = claims
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = tenant
    return jwt.encode(claims, config.dev_secret, algorithm="HS256")


def run_cli(argv: list[str] | None, config: AuthConfig) -> int:
    parser = argparse.ArgumentParser(description="Auth helpers (dev mode).")
    sub = parser.add_subparsers(dest="command", required=True)
    mint = sub.add_parser("mint", help="Print a dev-mode bearer token.")
    mint.add_argument("--sub", required=True, help="User id (the token's sub claim).")
    mint.add_argument("--role", action="append", default=[], help="Role claim value; repeatable.")
    mint.add_argument("--name", default="", help="Display name (preferred_username).")
    mint.add_argument("--ttl", type=int, default=3600, help="Lifetime in seconds.")
    mint.add_argument("--tenant", default="", help="Tenant id (written to OIDC_TENANT_CLAIM).")
    args = parser.parse_args(argv)
    try:
        token = mint_dev_token(
            config, args.sub, args.role, name=args.name, ttl_s=args.ttl, tenant=args.tenant
        )
        print(token)
    except AuthConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0

