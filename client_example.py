"""Minimal MCP client example.

Spawns ``mcp_server.py`` over stdio, lists its tools, and calls two of them.
Run with:

    python client_example.py
"""

from __future__ import annotations

import asyncio

from fastmcp import Client


async def main() -> None:
    async with Client("mcp_server.py") as client:
        tools = await client.list_tools()
        print("available tools:", [t.name for t in tools])

        categories = await client.call_tool("list_categories", {})
        print("categories:", categories.data)

        count = await client.call_tool(
            "count_rows",
            {"category": "REFUND", "intent": "get_refund"},
        )
        print("get_refund count:", count.data)


if __name__ == "__main__":
    asyncio.run(main())
