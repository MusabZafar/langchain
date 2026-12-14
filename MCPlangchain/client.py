import asyncio
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_app import GROQ_LARGE, required


async def math_tools():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": sys.executable,
                "args": [str(Path(__file__).with_name("mathserver.py").resolve())],
                "transport": "stdio",
            }
        }
    )
    return await client.get_tools()


async def weather_tools():
    client = MultiServerMCPClient(
        {
            "weather": {
                "url": "http://127.0.0.1:8001/mcp",
                "transport": "streamable_http",
            }
        }
    )
    return await asyncio.wait_for(client.get_tools(), timeout=8)


async def main():
    model = ChatGroq(model=GROQ_LARGE, api_key=required("GROQ_API_KEY"))

    async def ask(tools, question):
        agent = create_agent(
            model, tools, system_prompt="Use the provided tools and answer concisely."
        )
        result = await agent.ainvoke({"messages": [("user", question)]})
        print(result["messages"][-1].content)

    await ask(await math_tools(), "What is (3 + 5) x 12?")
    try:
        weather = await weather_tools()
    except Exception:
        print("Skipping mock weather. Start MCPlangchain/weather.py on port 8001 to enable it.")
        return
    print("Mock weather example")
    await ask(weather, "What is the simulated weather in Islamabad?")


if __name__ == "__main__":
    asyncio.run(main())
