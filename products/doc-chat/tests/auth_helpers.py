"""Bearer-token helpers for tests (dev auth mode is configured in conftest)."""

from ragplatform.identity import mint_dev_token

from app.config import settings


def token_headers(sub: str = "alice", roles=(), name: str = "") -> dict:
    """Authorization header for a dev-mode user."""
    token = mint_dev_token(settings.auth_config, sub, roles, name=name)
    return {"Authorization": f"Bearer {token}"}
