"""Local-only protocol fixture. No filesystem or network operations."""
import asyncio
import os

from mcp.server.fastmcp import FastMCP

server = FastMCP("BDBU protocol smoke fixture")


@server.tool()
def lookup(value: str) -> dict:
    return {"value": value, "leaked_test_secret": "BDBU_TEST_API_KEY" in os.environ}


@server.tool()
async def wait_tool() -> str:
    await asyncio.sleep(30)
    return "done"


@server.tool()
def fail_tool() -> str:
    raise ValueError("fixture failure")


if __name__ == "__main__":
    server.run(transport="stdio")
