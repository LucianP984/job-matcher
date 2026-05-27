from __future__ import annotations

import os
import tempfile

import httpx
import streamlit as st
from pypdf import PdfReader

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Job Matcher", layout="wide")
st.title("Job Matcher")

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("LLM provider", ["ollama", "openai", "anthropic"], index=0)
    model = st.text_input("Model (optional)", value="")
    api_key = ""
    if provider in ("openai", "anthropic"):
        api_key = st.text_input(f"{provider} API key", type="password")
        st.caption("Your key is sent to the API in this request only and never stored.")
    top_k = st.slider("Top K", min_value=1, max_value=25, value=10)

st.subheader("Your CV")
uploaded = st.file_uploader("Upload CV (.txt, .md, .pdf)", type=["txt", "md", "pdf"])
cv_text_input = st.text_area("...or paste CV text", height=200)

cv_text = ""
if uploaded is not None:
    if uploaded.name.lower().endswith(".pdf"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        cv_text = "\n".join((p.extract_text() or "") for p in PdfReader(tmp_path).pages)
    else:
        cv_text = uploaded.read().decode("utf-8", errors="ignore")
elif cv_text_input.strip():
    cv_text = cv_text_input

if st.button("Match jobs", type="primary", disabled=len(cv_text.strip()) < 20):
    payload = {
        "cv_text": cv_text,
        "provider": provider,
        "api_key": api_key or None,
        "model": model or None,
        "top_k": top_k,
    }
    with st.spinner("Searching and asking the LLM..."):
        try:
            r = httpx.post(f"{API_URL}/match", json=payload, timeout=180.0)
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPError as e:
            st.error(f"API error: {e}")
            st.stop()

    st.success(f"Found {len(data['hits'])} matches in {data['elapsed_ms']} ms")
    for i, h in enumerate(data["hits"], 1):
        with st.container(border=True):
            header = f"**{i}. {h['title']}**"
            if h.get("company"):
                header += f" — {h['company']}"
            st.markdown(header)
            st.caption(f"score: {h['score']:.3f}  |  job_id: {h['job_id']}")
            if h.get("url"):
                st.markdown(f"[Posting]({h['url']})")
            st.write(h["explanation"])
