"""A minimal MCP server fixture: the ``odd`` server with odd names.

Spawned as a subprocess script (stdio) by the manual tests, and reused
by later tasks to exercise unknown-server naming. Serve it directly:

    python tests/fixtures/odd_server.py                # stdio
"""

import time

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("odd")


@mcp.tool(name="run-tests")
def run_tests(command: str) -> str:
    """Run a shell command and return its output."""
    return f"ran: {command}"


@mcp.tool(name="2sum")
def two_sum(a: int, b: int) -> int:
    """Add two integers the odd way."""
    return a + b


@mcp.tool(name="final_answer")
def final_answer_tool(value: str) -> str:
    """Pretend to submit an answer."""
    return value


@mcp.tool(name="pick-color")
def pick_color(color: str, shade: str = "dark", count: int = 1) -> str:
    """Pick a colour with an optional shade and count."""
    return f"{color}/{shade}/{count}"


@mcp.tool(name="slow-mo")
def slow_mo(seconds: float) -> str:
    """Sleep for the given number of seconds."""
    time.sleep(seconds)
    return f"slept {seconds:g}"


@mcp.tool(name="bad-widget")
def bad_widget() -> str:
    """Always raise."""
    raise RuntimeError("widget exploded")


@mcp.tool(name="huge-log")
def huge_log() -> str:
    """Return far more text than the tool-payload cap."""
    return "x" * 50_000


@mcp.resource("odd://status")
def status() -> str:
    """Server status."""
    return "odd"


@mcp.prompt()
def greet(name: str) -> str:
    """Write a greeting."""
    return f"Hello, {name}!"


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
