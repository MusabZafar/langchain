import streamlit as st
from langchain.agents import create_agent
from langchain_community.tools import (
    ArxivQueryRun,
    DuckDuckGoSearchRun,
    WikipediaQueryRun,
)
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_groq import ChatGroq

from langchain_app import GROQ_MODEL

st.title("Chat with search")
st.caption(f"Questions can go to Groq ({GROQ_MODEL}), DuckDuckGo, arXiv and Wikipedia.")
api_key = st.sidebar.text_input("Groq API key", type="password")
if st.sidebar.button("Clear conversation"):
    st.session_state.pop("messages", None)
messages = st.session_state.setdefault("messages", [])
for msg in messages:
    st.chat_message(msg["role"]).write(msg["content"])
if question := st.chat_input("What would you like to research?"):
    if not api_key.strip():
        st.info("Enter your Groq API key.")
        st.stop()
    st.chat_message("user").write(question)
    tools = [
        DuckDuckGoSearchRun(),
        ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=1000)),
        WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
        ),
    ]
    agent = create_agent(ChatGroq(api_key=api_key, model=GROQ_MODEL), tools)
    turn = {"role": "user", "content": question}
    try:
        result = agent.invoke({"messages": messages[-10:] + [turn]}, {"recursion_limit": 12})
        reply = result["messages"][-1].content
        messages.extend([turn, {"role": "assistant", "content": reply}])
        st.chat_message("assistant").write(reply)
    except Exception:
        st.error("Search failed. Check service availability and model access.")
