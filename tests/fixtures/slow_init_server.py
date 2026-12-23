"""A minimal MCP server fixture that delays its initialization.

Spawned as a subprocess script (stdio) by the interrupted-startup
test: it writes its PID to the file named by the first argument, then
stalls for two seconds before answering ``initialize`` — long enough
for the caller's startup wait to be interrupted.
"""

import os
import sys
import time

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("slow")


@mcp.tool()
def ping() -> str:
    """Reply pong."""
    return "pong"


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    time.sleep(2.0)
    mcp.run()  # stdio transport by default
