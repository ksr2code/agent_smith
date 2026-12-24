"""A minimal MCP server fixture: the ``repl`` server with odd names.

Spawned as a subprocess script (stdio) by the CLI tests. The first two
tools derive to the same python name to exercise the collision path;
``slow`` sleeps so a test can interrupt one call in flight. Serve it
directly:

    python tests/fixtures/repl_server.py                # stdio
"""

import os
import time

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("repl")


@mcp.tool(name="a-b")
def a_dash_b(x: int) -> int:
    """Return x unchanged."""
    return x


@mcp.tool(name="a.b")
def a_dot_b(x: int) -> int:
    """Return x unchanged."""
    return x


@mcp.tool()
def slow(seconds: float) -> str:
    """Sleep for the given number of seconds and answer done."""
    # The test waits for this marker before interrupting the call.
    marker = os.environ.get("REPL_SERVER_MARKER")
    if marker:
        with open(marker, "w", encoding="utf-8") as file:
            file.write("started")
    time.sleep(seconds)
    return "done"


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
