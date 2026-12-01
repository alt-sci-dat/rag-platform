"""The Streamlit UI is an API client: it sends the user's token and never imports the engine."""

import ast
from pathlib import Path

import pytest

from ui.api_client import ApiError, DocChatClient

ROOT = Path(__file__).resolve().parents[1]


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


def test_client_sends_bearer_token(monkeypatch):
    seen = {}

    def fake_request(method, url, headers, timeout, **kw):
        seen.update(method=method, url=url, headers=headers, kw=kw)
        return _Resp(200, {"answer": "a", "citations": []})

    monkeypatch.setattr("ui.api_client.requests.request", fake_request)
    out = DocChatClient("http://api:8000/", "tok").chat("q?")
    assert out["answer"] == "a"
    assert seen["url"] == "http://api:8000/chat"
    assert seen["headers"] == {"Authorization": "Bearer tok"}
    assert seen["kw"]["json"] == {"question": "q?"}


def test_client_raises_api_error_with_status(monkeypatch):
    monkeypatch.setattr(
        "ui.api_client.requests.request",
        lambda *a, **k: _Resp(401, {"detail": "Missing bearer token"}),
    )
    with pytest.raises(ApiError) as e:
        DocChatClient("http://api:8000").me()
    assert e.value.status == 401
    assert "bearer" in e.value.detail


def test_ui_does_not_reach_the_engine_or_stores_directly():
    for rel in ("ui/streamlit_app.py", "ui/api_client.py", "app.py"):
        tree = ast.parse((ROOT / rel).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        forbidden = {
            m
            for m in imported
            if m.split(".")[0] in {"chromadb", "redis"} or m in {"app.engine", "app.ingest", "app.rag", "app.state"}
        }
        assert not forbidden, f"{rel} imports {forbidden}"
