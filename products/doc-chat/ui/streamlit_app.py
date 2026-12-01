"""Streamlit UI: a thin client of the DocChat API, behind sign-in.

The UI never touches the vector store or Redis. The user signs in with a
bearer token from the identity provider (in ``AUTH_MODE=dev``, one minted with
``python -m app.auth mint``); the token is checked against ``GET /me`` and then
sent on every API call, so the API enforces auth, per-user isolation, rate
limits and upload limits. Nothing is shown or callable until sign-in succeeds.
The token lives only in this browser session's server-side state.
"""

from __future__ import annotations

import html
import os

import streamlit as st

try:
    from ui.api_client import ApiError, DocChatClient
except ImportError:  # run from inside ui/ (e.g. a Space built from this folder)
    from api_client import ApiError, DocChatClient  # type: ignore[no-redef]

API_URL = os.getenv("DOCCHAT_API_URL", "http://127.0.0.1:8000")

CSS = """
<style>
    .main > div { padding-bottom: 2rem; }
    .stApp header { background-color: transparent; }
    .citation-block {
        background: #f0f2f6; border-radius: 8px; padding: 12px;
        margin: 8px 0; border-left: 4px solid #4CAF50;
    }
</style>
"""


def client() -> DocChatClient:
    return DocChatClient(API_URL, st.session_state.get("token", ""))


def sign_out(message: str = "") -> None:
    for key in ("token", "user", "messages", "indexed_docs", "chunks"):
        st.session_state.pop(key, None)
    if message:
        st.session_state.signin_error = message


def call(fn, *args):
    """Run an API call; a 401 signs the user out, other errors are shown."""
    try:
        return fn(*args)
    except ApiError as e:
        if e.status == 401:
            sign_out("Your session expired or the token was rejected. Sign in again.")
            st.rerun()
        st.error(f"{e.status}: {e.detail}")
        return None


def sign_in_page() -> None:
    st.title("📄 DocChat")
    st.subheader("Sign in")
    if err := st.session_state.pop("signin_error", ""):
        st.error(err)
    # AUTH_MODE=none on the API: no token needed (local development only).
    with st.form("signin"):
        token = st.text_input("Access token", type="password", help="A bearer token from your identity provider.")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        try:
            user = DocChatClient(API_URL, token.strip()).me()
        except ApiError as e:
            st.session_state.signin_error = (
                "Sign-in failed: the token was rejected."
                if e.status in (401, 403)
                else f"Sign-in failed ({e.status}): {e.detail}"
            )
            st.rerun()
        st.session_state.token = token.strip()
        st.session_state.user = user
        st.session_state.messages = []
        st.rerun()


def refresh_documents() -> None:
    docs = call(client().documents)
    if docs is not None:
        st.session_state.indexed_docs = docs.get("docs_ingested", [])
        st.session_state.chunks = docs.get("chunks_indexed", 0)


def render_citations(citations: list[dict], expanded: bool = False) -> None:
    if not citations:
        return
    with st.expander("📚 Sources", expanded=expanded):
        for c in citations:
            # Filenames and snippets come from uploaded PDFs: escape before rendering HTML.
            st.markdown(
                '<div class="citation-block">'
                f"<strong>{html.escape(str(c.get('filename', '')))}</strong> — "
                f"Page {int(c.get('page', 0))}<br>"
                f"<code>{html.escape(str(c.get('chunk_id', '')))}</code><br>"
                f"<em>\"{html.escape(str(c.get('snippet', ''))[:200])}...\"</em></div>",
                unsafe_allow_html=True,
            )


def chat_page() -> None:
    user = st.session_state.user
    st.session_state.setdefault("messages", [])
    if "indexed_docs" not in st.session_state:
        refresh_documents()

    with st.sidebar:
        st.title("📄 DocChat")
        st.caption(f"Signed in as {user.get('name') or user.get('subject')}")
        if st.button("Sign out", width="stretch"):
            sign_out()
            st.rerun()
        st.divider()
        st.subheader("Upload Documents")
        with st.form("upload", clear_on_submit=True):
            uploaded = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
            if st.form_submit_button("Upload") and uploaded:
                with st.spinner("Indexing..."):
                    result = call(client().upload, [(f.name, f.getvalue()) for f in uploaded])
                if result:
                    st.success(
                        f"✅ Indexed {result['filename']}: {result['pages']} pages, "
                        f"{result['chunks']} chunks in {result['time_taken']}s"
                    )
                    refresh_documents()
        st.divider()
        st.subheader("My Documents")
        if st.session_state.get("indexed_docs"):
            for doc in st.session_state.indexed_docs:
                st.markdown(f"- 📘 {doc}")
        else:
            st.caption("No documents indexed yet.")
        st.metric("Chunks Indexed", st.session_state.get("chunks", 0))
        if st.button("🧹 Clear conversation", width="stretch"):
            if call(client().clear_history) is not None:
                st.session_state.messages = []
                st.rerun()
        if st.button("🗑️ Delete my documents", type="secondary", width="stretch"):
            if call(client().delete_my_documents) is not None:
                st.session_state.messages = []
                refresh_documents()
                st.rerun()

    st.title("💬 Chat with Your Documents")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_citations(msg.get("citations", []))

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                result = call(client().chat, prompt)
            if result:
                st.markdown(result["answer"])
                render_citations(result.get("citations", []), expanded=True)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"], "citations": result.get("citations", [])}
                )


def main() -> None:
    st.set_page_config(page_title="DocChat", page_icon="📄", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if st.session_state.get("user"):
        chat_page()
    else:
        sign_in_page()


if __name__ == "__main__":
    main()
