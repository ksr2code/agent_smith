"""A minimal MCP server fixture: every list spans two pages.

Spawned as a subprocess script (stdio) by the client-manager tests.
Each of tools, resources and prompts returns one item (``first``) with
a ``nextCursor``, then a second page (``second``) without one.

Pass ``repeat`` as the first argument to make every page return the
same cursor: a probe for clients that must stop on an already-seen
cursor instead of walking the list forever.
"""

import asyncio
import sys

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

REPEAT = len(sys.argv) > 1 and sys.argv[1] == "repeat"

server = Server("paged")


def _page_index(request: types.PaginatedRequest | None) -> int:
    """Return which page the request asks for; repeat mode never turns."""
    if REPEAT:
        return 1
    has_cursor = bool(request and request.params and request.params.cursor)
    return 2 if has_cursor else 1


def _next_cursor(count: int) -> str | None:
    """Return the cursor for the page just served, if any."""
    if REPEAT:
        return "again"
    return None if count >= 2 else f"page-{count}"


@server.list_tools()
async def list_tools(
    request: types.ListToolsRequest,
) -> types.ListToolsResult:
    """Serve the paged tool list."""
    count = _page_index(request)
    tool = types.Tool(
        name="first" if count == 1 else "second",
        description="A paged tool.",
        inputSchema={"type": "object", "properties": {}},
    )
    return types.ListToolsResult(tools=[tool], nextCursor=_next_cursor(count))


@server.list_resources()
async def list_resources(
    request: types.ListResourcesRequest,
) -> types.ListResourcesResult:
    """Serve the paged resource list."""
    count = _page_index(request)
    uri = "paged://first" if count == 1 else "paged://second"
    resource = types.Resource(uri=uri, name=uri, description="A paged one.")
    return types.ListResourcesResult(
        resources=[resource], nextCursor=_next_cursor(count)
    )


@server.list_prompts()
async def list_prompts(
    request: types.ListPromptsRequest,
) -> types.ListPromptsResult:
    """Serve the paged prompt list."""
    count = _page_index(request)
    prompt = types.Prompt(
        name="first" if count == 1 else "second",
        description="A paged prompt.",
    )
    return types.ListPromptsResult(
        prompts=[prompt], nextCursor=_next_cursor(count)
    )


if __name__ == "__main__":

    async def run() -> None:
        async with stdio_server() as (read, write):
            await server.run(
                read, write, server.create_initialization_options()
            )

    asyncio.run(run())
