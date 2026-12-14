import os

from langchain_anthropic import ChatAnthropic

from . import required


def router_model():
    return ChatAnthropic(
        api_key=required("AGENTROUTER_API_KEY"),
        base_url="https://agentrouter.org",
        model=os.getenv("AGENTROUTER_MODEL") or "gpt-5.6-sol",
        timeout=45,
        max_retries=1,
    )
