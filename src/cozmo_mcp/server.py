"""
server.py — Generic FastMCP server bootstrap and lifecycle.
"""

from __future__ import annotations

import asyncio
from fastmcp import FastMCP

from cozmo_mcp import cozmo


mcp = FastMCP("Cozmo Controller")
cozmo.register_tools(mcp)


async def cleanup() -> None:
    """Clean up robot connection on shutdown."""
    await cozmo.cleanup_cozmo()


def main() -> None:
    """Start the generic FastMCP server."""
    try:
        mcp.run()
    except KeyboardInterrupt:
        asyncio.run(cleanup())


if __name__ == "__main__":
    main()
