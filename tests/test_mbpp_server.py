"""Transport smoke tests for the mbpp-tools server (T11): stdio spawns
this module as a subprocess; streamable HTTP serves the same app on an
ephemeral localhost port.
"""

import asyncio
import json
import os
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

MODULE_PATH = Path(__file__).resolve().parent.parent / "mcp_tools_mbpp.py"
TIMEOUT = timedelta(seconds=10)
SECONDS = 10.0

PASSING_ARGS = {"code": "x = 1\n", "test_list": ["assert x == 1"]}
EXPECTED_TEXT = {"success": True, "output": ""}


async def _list_tools_stdio(errlog: TextIO) -> tuple[set[str], list[str]]:
    params = StdioServerParameters(
        command=sys.executable, args=[str(MODULE_PATH)], env=dict(os.environ)
    )
    async with (
        stdio_client(params, errlog=errlog) as (read, write),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        tools = await asyncio.wait_for(session.list_tools(), timeout=SECONDS)
        names = {tool.name for tool in tools.tools}
        order = [
            list(tool.inputSchema["properties"])
            for tool in tools.tools
            if tool.name == "run_tests"
        ]
        return names, order[0]


async def _call_stdio(
    errlog: TextIO, name: str, arguments: dict[str, object]
) -> object:
    params = StdioServerParameters(
        command=sys.executable, args=[str(MODULE_PATH)], env=dict(os.environ)
    )
    async with (
        stdio_client(params, errlog=errlog) as (read, write),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        return await asyncio.wait_for(
            session.call_tool(name, arguments), timeout=SECONDS
        )


def test_stdio_lists_the_single_tool() -> None:
    # Catches: a missing, renamed or misordered tool registration.
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        names, param_order = asyncio.run(_list_tools_stdio(errlog))
    assert names == {"run_tests"}
    assert param_order == ["code", "test_list", "test_imports"]


def test_stdio_run_tests_call() -> None:
    # Catches: a broken dispatch or result shape over stdio.
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        result = asyncio.run(_call_stdio(errlog, "run_tests", PASSING_ARGS))
    assert not result.isError
    assert json.loads(str(result.content[0].text)) == EXPECTED_TEXT


def test_stdio_embedded_nul_is_a_failed_test() -> None:
    # Catches: invalid candidate source surfacing as a tool error.
    args = {"code": "x = 1" + chr(0), "test_list": []}
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        result = asyncio.run(_call_stdio(errlog, "run_tests", args))
    assert not result.isError
    assert json.loads(str(result.content[0].text)) == {
        "success": False,
        "output": "ValueError: source code string cannot contain null bytes",
    }


def _serve_mbpp_http() -> tuple[str, object]:
    """Serve the module's streamable-HTTP app on an ephemeral port."""
    import uvicorn

    from mcp_tools_mbpp import mcp

    app = mcp.streamable_http_app()
    path = next(
        route.path
        for route in app.routes
        if getattr(route, "path", "").endswith("mcp")
    )
    for _attempt in range(2):
        config = uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning"
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + SECONDS
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if server.started and server.servers and server.servers[0].sockets:
            port = server.servers[0].sockets[0].getsockname()[1]
            return f"http://127.0.0.1:{port}{path}", server
        server.should_exit = True
        thread.join(timeout=5)
    raise RuntimeError("uvicorn did not start within two attempts")


async def _use_http(url: str) -> str:
    async with (
        streamable_http_client(url) as (read, write, _session_id),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        result = await asyncio.wait_for(
            session.call_tool("run_tests", PASSING_ARGS), timeout=SECONDS
        )
        assert not result.isError
        return str(result.content[0].text)


def test_streamable_http_run_tests_call() -> None:
    # Catches: the HTTP transport regressing independently of stdio.
    url, server = _serve_mbpp_http()
    try:
        text = asyncio.run(_use_http(url))
        assert json.loads(text) == EXPECTED_TEXT
    finally:
        server.should_exit = True
