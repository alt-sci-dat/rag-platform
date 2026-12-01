---
title: DocChat UI
emoji: 📄
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: 1.67.0
app_file: streamlit_app.py
pinned: false
---

# DocChat UI

Sign in, upload PDFs and chat with their content. This UI is a client of the DocChat API, which must be running separately.

Set the variable `DOCCHAT_API_URL` to your API (e.g., `https://docchat-api.koyeb.app`). Users sign in with an access token from your identity provider; every call goes to the API with that token.
