"""Authentication and roles for this product.

The implementation is shared by every product: see ``ragplatform.identity``.
This module re-exports it and keeps the dev-token command working::

    python -m rag.auth mint --sub alice [--role admin] [--ttl 3600]
"""

from __future__ import annotations

import sys

from ragplatform.identity import (
    AUTH_MODES,
    DEV_AUDIENCE,
    DEV_ISSUER,
    ROLE_ADMIN,
    ROLE_USER,
    AuthConfig,
    AuthConfigError,
    AuthError,
    Authenticator,
    Principal,
    map_roles,
    mint_dev_token,
    run_cli,
)

__all__ = [
    "AUTH_MODES",
    "DEV_AUDIENCE",
    "DEV_ISSUER",
    "ROLE_ADMIN",
    "ROLE_USER",
    "AuthConfig",
    "AuthConfigError",
    "AuthError",
    "Authenticator",
    "Principal",
    "map_roles",
    "mint_dev_token",
    "run_cli",
]


if __name__ == "__main__":
    from rag.config import get_settings

    sys.exit(run_cli(None, get_settings().auth))
