import os
import re
import numexpr
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()

# 1. Page Configuration
st.set_page_config(
    page_title="Math Problem Solver & Research Assistant",
    page_icon="🧮",
    layout="centered",
)
st.title("🧮 Math & Reasoning Assistant")
st.caption("Powered by Groq & LangChain")

# 2. Sidebar Settings (API Key, Model Selection, Chat Reset)
with st.sidebar:
    st.header("Settings")
    groq_api_key = st.text_input(
        label="Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get a free API key from console.groq.com",
    )
    model_name = st.selectbox(
        "Select Groq Model",
        options=[
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ],
        index=0,
    )
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "Hi! I'm a math & reasoning assistant. Ask me any word problem or trivia question.",
            }
        ]
        st.rerun()

if not groq_api_key:
    st.info("👈 Please enter your Groq API key in the sidebar (or set `GROQ_API_KEY` in `.env`) to continue.")
    st.stop()


# 3. Define Modern, Safe Tools
@tool
def calculator(expression: str) -> str:
    """Evaluate a pure mathematical arithmetic expression (e.g., '5 - 2 + 7 - 3 + 12 + (2 * 25)').
    Only pass numbers and math operators (+, -, *, /, **, parentheses). Do not pass words or variables.
    """
    cleaned = expression.strip().replace("^", "**")
    if not re.fullmatch(r"[0-9+\-*/().\s]+", cleaned):
        return "Error: Input must contain only numbers and math operators (+, -, *, /, **, parentheses)."
    try:
        result = numexpr.evaluate(cleaned).item()
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for factual background information, definitions, or real-world data."""
    return wiki_wrapper.run(query)


# 4. Initialize LLM & Agent (Cached so it doesn't rebuild on every rerun)
@st.cache_resource
def build_agent(api_key: str, model: str):
    llm = ChatGroq(model=model, groq_api_key=api_key, temperature=0)
    system_prompt = (
        "You are a precise mathematical and logical reasoning assistant. "
        "Break down word problems step by step, use the `calculator` tool for all arithmetic "
        "so there are zero calculation mistakes, and use `wikipedia_search` when factual lookup is needed. "
        "Present the final explanation clearly in bullet points."
    )
    return create_agent(
        model=llm,
        tools=[calculator, wikipedia_search],
        system_prompt=system_prompt,
    )


agent = build_agent(groq_api_key, model_name)

# 5. Session State & Chat History Rendering
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hi! I'm a math & reasoning assistant. Ask me any word problem or trivia question.",
        }
    ]

for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

# 6. Example Prompt Helper + Native Chat Input
sample_question = (
    "I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. "
    "Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries "
    "contains 25 berries. How many total pieces of fruit do I have at the end?"
)

if len(st.session_state["messages"]) == 1:
    if st.button("✨ Try Sample Word Problem"):
        st.session_state["prefill_prompt"] = sample_question
        st.rerun()

user_prompt = st.chat_input("Ask a math problem or question...")
if "prefill_prompt" in st.session_state:
    user_prompt = st.session_state.pop("prefill_prompt")

# 7. Run Agent & Display Tool Steps Cleanly
if user_prompt:
    st.session_state["messages"].append({"role": "user", "content": user_prompt})
    st.chat_message("user").write(user_prompt)

    with st.chat_message("assistant"):
        with st.status("Thinking & calculating...", expanded=False) as status:
            try:
                # Pass full conversation history to the LangGraph-backed agent
                result = agent.invoke({"messages": st.session_state["messages"]})

                # Show which tools the agent called inside the collapsible status box
                for msg in result["messages"]:
                    if getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            st.write(f"🔧 **Tool:** `{tc['name']}` → `{tc['args']}`")

                final_answer = result["messages"][-1].content
                status.update(label="Solved!", state="complete", expanded=False)
                st.markdown(final_answer)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": final_answer}
                )
            except Exception as e:
                status.update(label="Error", state="error")
                st.error(f"Something went wrong: {e}")
