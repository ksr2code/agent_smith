"""A minimal MCP server fixture: the ``repl`` server with odd names.

Spawned as a subprocess script (stdio) by the CLI tests. Its two tools
derive to the same python name to exercise the collision path. Serve it
directly:

    python tests/fixtures/repl_server.py                # stdio
"""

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


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
