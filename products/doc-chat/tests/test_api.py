"""End-to-end API tests: upload -> chat -> clear -> reset, with per-user isolation."""

import uuid

import pytest

from app.rag import NO_DOCS_MESSAGE
from tests.auth_helpers import token_headers

RBI = "The Reserve Bank of India kept the repo rate unchanged at 6.50 percent in its policy review."
WEATHER = "Mumbai receives heavy monsoon rainfall between June and September every year."


def sid() -> dict:
    """Headers for a fresh, unique user."""
    return token_headers(f"user-{uuid.uuid4().hex[:8]}")


def upload(client, user, data, name="doc.pdf"):
    return client.post(
        "/upload", headers=user, files=[("files", (name, data, "application/pdf"))]
    )


def docs(client, user) -> dict:
    r = client.get("/documents", headers=user)
    assert r.status_code == 200, r.text
    return r.json()


def chat(client, user, question):
    return client.post("/chat", json={"question": question}, headers=user)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_ready"] is True
    assert body["embed_model"] == "hash"
    assert "docs_ingested" not in body


def test_new_user_has_no_documents(client):
    assert docs(client, sid()) == {"chunks_indexed": 0, "docs_ingested": []}


def test_upload_then_chat_returns_cited_answer(client, pdf_bytes, llm_calls):
    s = sid()
    r = upload(client, s, pdf_bytes([RBI, WEATHER]), "rbi.pdf")
    assert r.status_code == 200, r.text
    assert r.json()["pages"] == 2
    assert r.json()["chunks"] >= 2

    assert docs(client, s)["docs_ingested"] == ["rbi.pdf"]

    r = chat(client, s, "What is the repo rate?")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "6.50%" in body["answer"]
    assert len(body["citations"]) == 1
    assert body["citations"][0]["filename"] == "rbi.pdf"
    assert len(llm_calls) == 1
    assert "repo rate" in llm_calls[0][-1]["content"]


def test_chat_without_documents(client, llm_calls):
    r = chat(client, sid(), "anything?")
    assert r.status_code == 200
    assert r.json()["answer"] == NO_DOCS_MESSAGE
    assert llm_calls == []


def test_empty_question_is_answered_without_llm(client, pdf_bytes, llm_calls):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    r = chat(client, s, "   ")
    assert r.status_code == 200
    assert r.json()["citations"] == []
    assert llm_calls == []


def test_users_cannot_see_each_others_documents(client, pdf_bytes, llm_calls):
    a, b = sid(), sid()
    upload(client, a, pdf_bytes([RBI]), "shared-name.pdf")
    upload(client, b, pdf_bytes([WEATHER]), "shared-name.pdf")

    # Same filename for two users must not overwrite each other.
    assert docs(client, a)["chunks_indexed"] == 1
    assert docs(client, b)["chunks_indexed"] == 1

    chat(client, b, "repo rate?")
    context = llm_calls[-1][-1]["content"]
    assert "monsoon" in context
    assert "Reserve Bank" not in context


def test_documents_follow_the_user_not_the_token(client, pdf_bytes):
    upload(client, token_headers("carol"), pdf_bytes([RBI]), "c.pdf")
    # A new token for the same user (e.g. after re-login) sees the same documents.
    assert docs(client, token_headers("carol"))["docs_ingested"] == ["c.pdf"]


def test_client_supplied_session_id_is_ignored(client, pdf_bytes, llm_calls):
    a, b = sid(), sid()
    upload(client, a, pdf_bytes([RBI]), "a.pdf")
    # Old-style session ids in the request cannot reach another user's documents.
    r = client.post(
        "/chat", json={"question": "repo rate?", "session_id": "anything"}, headers=b
    )
    assert r.json()["answer"] == NO_DOCS_MESSAGE


def test_reset_only_deletes_own_documents(client, pdf_bytes):
    a, b = sid(), sid()
    upload(client, a, pdf_bytes([RBI]), "a.pdf")
    upload(client, b, pdf_bytes([WEATHER]), "b.pdf")

    r = client.post("/reset", headers=a)
    assert r.status_code == 200
    assert "Removed 1 chunks" in r.json()["message"]

    assert docs(client, a)["chunks_indexed"] == 0
    assert docs(client, b)["docs_ingested"] == ["b.pdf"]


def test_reupload_replaces_previous_chunks(client, pdf_bytes):
    s = sid()
    upload(client, s, pdf_bytes([RBI, WEATHER, RBI]), "doc.pdf")
    assert docs(client, s)["chunks_indexed"] == 3
    upload(client, s, pdf_bytes([RBI]), "doc.pdf")
    assert docs(client, s)["chunks_indexed"] == 1


def test_upload_invalidates_cached_answers(client, pdf_bytes, llm_calls):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    q = "What is the repo rate?"
    chat(client, s, q)
    chat(client, s, q)
    assert len(llm_calls) == 1  # second answer served from cache

    upload(client, s, pdf_bytes([WEATHER]), "more.pdf")
    chat(client, s, q)
    assert len(llm_calls) == 2


def test_clear_drops_history(client, pdf_bytes, llm_calls):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    chat(client, s, "first question")
    chat(client, s, "second question")
    assert any("Previous conversation" in m["content"] for m in llm_calls[-1])

    assert client.post("/clear", headers=s).status_code == 200
    chat(client, s, "third question")
    assert not any("Previous conversation" in m["content"] for m in llm_calls[-1])


@pytest.mark.parametrize(
    "name,data,detail",
    [
        ("notes.txt", b"hello", "is not a PDF"),
        ("fake.pdf", b"not really a pdf", "not a valid PDF"),
    ],
)
def test_upload_rejects_non_pdfs(client, name, data, detail):
    r = upload(client, sid(), data, name)
    assert r.status_code == 422
    assert detail in r.json()["detail"]


def test_upload_rejects_too_many_files(client, pdf_bytes):
    pdf = pdf_bytes([RBI])
    files = [("files", (f"{i}.pdf", pdf, "application/pdf")) for i in range(6)]
    r = client.post("/upload", files=files)
    assert r.status_code == 422


def test_upload_rejects_oversized_file(client, pdf_bytes, monkeypatch):
    monkeypatch.setattr("app.main.settings.max_upload_mb", 0)
    r = upload(client, sid(), pdf_bytes([RBI]))
    assert r.status_code == 422
    assert "exceeds" in r.json()["detail"]


def test_llm_failure_returns_friendly_message(client, pdf_bytes, monkeypatch):
    from app.rag import LLM_UNAVAILABLE_MESSAGE, RAGEngine

    def boom(self, messages):
        raise RuntimeError("429")

    monkeypatch.setattr(RAGEngine, "_call_llm", boom)
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    r = chat(client, s, "repo rate?")
    assert r.status_code == 200
    assert r.json()["answer"] == LLM_UNAVAILABLE_MESSAGE


# --- admin --------------------------------------------------------------------


def test_admin_can_list_and_reset_owners(client, pdf_bytes):
    alice, bob = token_headers("alice", name="alice@corp"), token_headers("bob")
    admin = token_headers("root", ["admin"])
    upload(client, alice, pdf_bytes([RBI]), "a.pdf")
    upload(client, bob, pdf_bytes([WEATHER, RBI]), "b.pdf")

    r = client.get("/admin/owners", headers=admin)
    assert r.status_code == 200, r.text
    owners = {o["label"]: o for o in r.json()}
    assert owners["alice@corp"]["documents"] == ["a.pdf"]
    assert owners["bob"]["chunks"] == 2

    me = client.get("/me", headers=alice).json()
    assert me["id"] == owners["alice@corp"]["owner_id"]

    r = client.post(f"/admin/owners/{me['id']}/reset", headers=admin)
    assert r.status_code == 200
    assert docs(client, alice)["chunks_indexed"] == 0
    assert docs(client, bob)["chunks_indexed"] == 2


def test_admin_endpoints_need_admin_role(client):
    user = token_headers("mallory")
    owner = "u_" + "0" * 32
    assert client.get("/admin/owners", headers=user).status_code == 403
    assert client.post(f"/admin/owners/{owner}/reset", headers=user).status_code == 403


def test_admin_reset_validates_owner_id(client):
    admin = token_headers("root", ["admin"])
    assert client.post("/admin/owners/../reset", headers=admin).status_code in (404, 422)
    assert client.post("/admin/owners/not-an-owner/reset", headers=admin).status_code == 422


def test_me(client):
    r = client.get("/me", headers=token_headers("dana", ["admin"], name="Dana"))
    body = r.json()
    assert (body["subject"], body["name"], body["roles"]) == ("dana", "Dana", ["admin", "user"])
