"""HTTP client the Streamlit UI uses to talk to the DocChat API.

The UI holds no engine, vector store or Redis connection of its own: every
read and write goes through the API with the signed-in user's bearer token,
so the API's authentication, per-user isolation, rate limits and upload
checks apply to the UI exactly as they do to any other client.
"""

from __future__ import annotations

from dataclasses import dataclass

import requests

DEFAULT_TIMEOUT_S = 120


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


@dataclass
class DocChatClient:
    base_url: str
    token: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            resp = requests.request(
                method,
                self.base_url.rstrip("/") + path,
                headers=self._headers(),
                timeout=self.timeout_s,
                **kwargs,
            )
        except requests.RequestException as e:
            raise ApiError(503, f"API unreachable: {e.__class__.__name__}") from e
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise ApiError(resp.status_code, str(detail)[:500])
        return resp.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def me(self) -> dict:
        return self._request("GET", "/me")

    def documents(self) -> dict:
        return self._request("GET", "/documents")

    def upload(self, files: list[tuple[str, bytes]]) -> dict:
        parts = [("files", (name, data, "application/pdf")) for name, data in files]
        return self._request("POST", "/upload", files=parts)

    def chat(self, question: str) -> dict:
        return self._request("POST", "/chat", json={"question": question})

    def clear_history(self) -> dict:
        return self._request("POST", "/clear")

    def delete_my_documents(self) -> dict:
        return self._request("POST", "/reset")
