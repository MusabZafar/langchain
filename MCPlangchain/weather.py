from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Mock weather", host="127.0.0.1", port=8001, stateless_http=True, json_response=True)


@mcp.tool()
async def get_weather(location: str) -> str:
    """Return fictional weather for an MCP demonstration."""
    return f"Mock forecast for {location}: light rain."


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
