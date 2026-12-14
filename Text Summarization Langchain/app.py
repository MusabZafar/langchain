import streamlit as st
from langchain_groq import ChatGroq

from langchain_app import GROQ_MODEL
from langchain_app.documents import SAMPLE, read_pdf

st.title("Summarize a PDF")
st.caption(
    f"The document text goes to Groq ({GROQ_MODEL}). Leave the upload empty to use a fictional budget speech."
)
key = st.text_input("Groq API key", type="password")
file = st.file_uploader("Text PDF", type="pdf")
if st.button("Summarize"):
    if not key.strip():
        st.error("Enter a Groq key first.")
        st.stop()
    try:
        pages = (
            read_pdf(file.name, file.getvalue())
            if file
            else read_pdf(SAMPLE.name, SAMPLE.read_bytes())
        )
        text = "\n".join(p.page_content for p in pages)
        if len(text) > 40000:
            st.error("Choose a shorter excerpt of at most 40,000 characters.")
        else:
            llm = ChatGroq(model=GROQ_MODEL, api_key=key.strip())
            st.write(
                llm.invoke(
                    [
                        (
                            "system",
                            "Summarize this document faithfully. Preserve key figures and dates.",
                        ),
                        ("human", text),
                    ]
                ).content
            )
    except Exception:
        st.error("Check the PDF text and Groq credentials.")
