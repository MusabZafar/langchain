from pathlib import Path

import streamlit as st
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from langchain_app import GROQ_LARGE
from langchain_app.database import classroom, mysql, read_tool

st.title("Chat with SQL")
st.caption(
    f"Groq ({GROQ_LARGE}) receives the question, selected table schema and returned values. Use demo data only."
)
remote = st.sidebar.radio("Database", ["SQLite classroom", "MySQL"]) == "MySQL"
table = "STUDENT"
if remote:
    host = st.sidebar.text_input("Host")
    user = st.sidebar.text_input("SELECT-only user")
    password = st.sidebar.text_input("Password", type="password")
    database = st.sidebar.text_input("Database")
    table = st.sidebar.text_input("Approved table")
key = st.sidebar.text_input("Groq API key", type="password")
scope = (host, user, database, table) if remote else ("classroom",)
if st.session_state.get("scope") != scope or st.sidebar.button("Clear history"):
    st.session_state.scope = scope
    st.session_state.messages = []
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])
if question := st.chat_input("Ask about the selected table"):
    if not key.strip() or (remote and not all((host, user, password, database, table))):
        st.error("Enter the API key and all connection details.")
        st.stop()
    st.chat_message("user").write(question)
    try:
        engine = (
            mysql(host, user, password, database)
            if remote
            else classroom(Path(__file__).with_name("student.db"))
        )
        reader, columns = read_tool(engine, table)
        agent = create_agent(
            ChatGroq(model=GROQ_LARGE, api_key=key, temperature=0),
            [reader],
            system_prompt=f"Use read_rows for {table} with exact columns {columns}. Explain the 25-row limit when relevant.",
        )
        turn = {"role": "user", "content": question}
        result = agent.invoke(
            {"messages": st.session_state.messages[-8:] + [turn]}, {"recursion_limit": 10}
        )
        answer = result["messages"][-1].content
        st.session_state.messages.extend([turn, {"role": "assistant", "content": answer}])
        st.chat_message("assistant").write(answer)
    except Exception:
        st.error("Check the SELECT-only account, table, connection and Groq settings.")
