"""A minimal MCP server fixture: the ``slow`` server with one tool.

Spawned as a subprocess script (stdio) by the CLI tests to interrupt a
tool call in flight; the repl server cannot serve the call because its
colliding names leave the REPL without any tools. Serve it directly:

    python tests/fixtures/slow_server.py                # stdio
"""

import os
import time

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("slow")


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
