"""Streamlit entry point (e.g. a single-container Space on port 7860).

The UI is an API client behind sign-in (see ui/streamlit_app.py). If
DOCCHAT_API_URL is not set, the API is started in this process on
127.0.0.1:8000 (loopback only) so a single container still works; the UI
then talks to it over HTTP like any other client, with the same auth.
"""

import os
import threading

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")


def _start_embedded_api() -> None:
    import uvicorn

    port = int(os.getenv("EMBEDDED_API_PORT", "8000"))
    os.environ["DOCCHAT_API_URL"] = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config("app.main:app", host="127.0.0.1", port=port))
    server.install_signal_handlers = lambda: None  # signals belong to Streamlit
    threading.Thread(target=server.run, daemon=True, name="docchat-api").start()


if not os.getenv("DOCCHAT_API_URL"):
    import streamlit as st

    @st.cache_resource
    def _embedded_api() -> bool:
        _start_embedded_api()
        return True

    _embedded_api()
    os.environ["DOCCHAT_API_URL"] = f"http://127.0.0.1:{os.getenv('EMBEDDED_API_PORT', '8000')}"

from ui.streamlit_app import main  # noqa: E402

main()
