"""Shared configuration for the LangChain examples."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def configure():
    # Keep exported variables authoritative. A key alone must never enable tracing.
    load_dotenv(ROOT / ".env")
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"


configure()
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"
GROQ_LARGE = os.getenv("GROQ_LARGE_MODEL") or "openai/gpt-oss-120b"
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
GEMINI_PRO = os.getenv("GEMINI_PRO_MODEL") or "gemini-3.8-flash"
HF_MODEL = os.getenv("HF_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
EMBED_MODEL = os.getenv("EMBED_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"


def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in the environment or project .env first.")
    return value


def streamlit_apps():
    return sorted(
        file
        for file in ROOT.glob("*/*.py")
        if file.parent.name != "tests"
        and "import streamlit as st" in file.read_text(encoding="utf-8")
    )


def main():
    """List runnable demos without starting paid or interactive clients."""
    print("LangChain examples (run from the project directory)")
    for file in streamlit_apps():
        print(f'uv run streamlit run "{file.relative_to(ROOT)}"')
    print("uv run python codingChatBot/app.py")
    print("uv run python llmChatbot/langchain/serve.py")
    print("uv run python MCPlangchain/main.py")
