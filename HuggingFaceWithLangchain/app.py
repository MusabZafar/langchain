import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint

from langchain_app import HF_MODEL
from langchain_app.web_text import SITES, load_text

st.title("Summarize a video or web page")
st.caption("Public YouTube transcripts and direct HTTPS pages from " + ", ".join(sorted(SITES)))
st.caption(f"The first 12,000 characters go to the Hugging Face endpoint for {HF_MODEL}.")
with st.form("summarize"):
    token = st.text_input("Hugging Face API token", type="password")
    url = st.text_input("URL")
    submit = st.form_submit_button("Summarize")
if submit:
    if not token.strip() or not url.strip():
        st.error("Enter a token and URL.")
        st.stop()
    try:
        text = load_text(url)
        if not text.strip():
            raise ValueError
        llm = HuggingFaceEndpoint(
            repo_id=HF_MODEL,
            task="text-generation",
            huggingfacehub_api_token=token.strip(),
            max_new_tokens=450,
            timeout=45,
        )
        st.write(
            llm.invoke("Summarize the following source in at most 300 words.\n\n" + text[:12000])
        )
    except Exception:
        st.error(
            "Check the direct URL, transcript availability, token and model support for text generation."
        )
