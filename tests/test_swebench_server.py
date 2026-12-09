"""Transport smoke tests for the swebench-tools server (T10).

stdio spawns THIS module as a subprocess with a temporary TESTBED_PATH
in its environment; streamable HTTP serves the same app on an
ephemeral localhost port in a background thread. Every await is
wrapped in a timeout so a hang fails the test instead of stalling the
suite (same conventions as test_mcp_hello).
"""

import asyncio
import os
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import TextIO

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

MODULE_PATH = Path(__file__).resolve().parent.parent / "mcp_tools_swebench.py"
TIMEOUT = timedelta(seconds=10)
SECONDS = 10.0

TOOL_NAMES = {
    "read_file",
    "edit_file",
    "list_files",
    "search_code",
    "search_function_or_class_definition_in_code",
    "find_references",
    "run_tests",
    "get_patch",
    "run_command",
}


@pytest.fixture()
def sweb_testbed(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text(
        "def run():\n    return 1\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")
    return tmp_path


def _server_env(testbed: Path) -> dict[str, str]:
    return {**os.environ, "TESTBED_PATH": str(testbed)}


async def _list_tools_stdio(errlog: TextIO, env: dict[str, str]) -> set[str]:
    params = StdioServerParameters(
        command=sys.executable, args=[str(MODULE_PATH)], env=env
    )
    async with (
        stdio_client(params, errlog=errlog) as (read, write),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        tools = await asyncio.wait_for(session.list_tools(), timeout=SECONDS)
        return {tool.name for tool in tools.tools}


async def _call_stdio(
    errlog: TextIO,
    env: dict[str, str],
    name: str,
    arguments: dict[str, object],
) -> object:
    params = StdioServerParameters(
        command=sys.executable, args=[str(MODULE_PATH)], env=env
    )
    async with (
        stdio_client(params, errlog=errlog) as (read, write),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        return await asyncio.wait_for(
            session.call_tool(name, arguments), timeout=SECONDS
        )


def test_stdio_lists_all_nine_tools(sweb_testbed: Path) -> None:
    # Catches: a missing or renamed tool registration over stdio.
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        names = asyncio.run(
            _list_tools_stdio(errlog, _server_env(sweb_testbed))
        )
    assert names == TOOL_NAMES


def test_stdio_list_files_call(sweb_testbed: Path) -> None:
    # Catches: a broken tool dispatch or wrong result content over stdio.
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        result = asyncio.run(
            _call_stdio(errlog, _server_env(sweb_testbed), "list_files", {})
        )
    assert not result.isError
    assert result.content[0].text.splitlines() == [
        "README.md",
        "pkg/core.py",
    ]


def test_stdio_read_file_escape_is_error(sweb_testbed: Path) -> None:
    # Catches: escapes leaking through the MCP boundary as successful results.
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        result = asyncio.run(
            _call_stdio(
                errlog,
                _server_env(sweb_testbed),
                "read_file",
                {"filepath": "../outside.txt"},
            )
        )
    assert result.isError


def _serve_sweb_http() -> tuple[str, object]:
    """Serve the module's streamable-HTTP app on an ephemeral port."""
    import uvicorn

    from mcp_tools_swebench import mcp

    app = mcp.streamable_http_app()
    path = next(
        route.path
        for route in app.routes
        if getattr(route, "path", "").endswith("mcp")
    )
    for _attempt in range(2):  # startup can flake under suite load
        config = uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning"
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + SECONDS
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if server.started and server.servers:
            port = server.servers[0].sockets[0].getsockname()[1]
            return f"http://127.0.0.1:{port}{path}", server
        server.should_exit = True
        thread.join(timeout=5)
    raise RuntimeError("uvicorn did not start within two attempts")


async def _use_http(url: str) -> tuple[set[str], str]:
    """Connect over streamable HTTP: list tools, then call one."""
    async with (
        streamable_http_client(url) as (read, write, _session_id),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        tools = await asyncio.wait_for(session.list_tools(), timeout=SECONDS)
        result = await asyncio.wait_for(
            session.call_tool("list_files", {}), timeout=SECONDS
        )
        assert not result.isError
        return (
            {tool.name for tool in tools.tools},
            str(result.content[0].text),
        )


# Catches: a broken HTTP transport, an HTTP-only dispatch failure,
# or a change in whether sync tools occupy the event loop.
def test_streamable_http_lists_calls_and_blocks(
    sweb_testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The app runs in THIS process: get_backend() reads the env here.
    # NOTE: the app is served exactly ONCE per process — FastMCP's
    # streamable session manager is single-use, so no second serve.
    monkeypatch.setenv("TESTBED_PATH", str(sweb_testbed))
    url, server = _serve_sweb_http()
    try:
        names, listing = asyncio.run(_use_http(url))
        assert names == TOOL_NAMES
        # A real tool call over HTTP, not only list_tools.
        assert listing == "README.md\npkg/core.py"
        blocked = asyncio.run(_probe_loop_blocking(url))
    finally:
        server.should_exit = True
    assert blocked


async def _probe_loop_blocking(url: str) -> bool:
    """True when session B is NOT served while session A's sync tool
    call (run_command sleeping 5 s) occupies the server event loop."""

    async def session_a() -> None:
        async with (
            streamable_http_client(url) as (r, w, _),
            ClientSession(r, w, read_timeout_seconds=TIMEOUT) as session,
        ):
            await asyncio.wait_for(session.initialize(), timeout=SECONDS)
            await session.call_tool(
                "run_command", {"command": "sleep 5", "workdir": "."}
            )

    async def session_b() -> str:
        async with (
            streamable_http_client(url) as (r, w, _),
            ClientSession(r, w, read_timeout_seconds=TIMEOUT) as session,
        ):
            await asyncio.wait_for(session.initialize(), timeout=SECONDS)
            # A real, cheap tool call — not a nonexistent tool name.
            result = await asyncio.wait_for(
                session.call_tool("list_files", {}), timeout=2.0
            )
            assert not result.isError
            return str(result.content[0].text)

    task_a = asyncio.create_task(session_a())
    await asyncio.sleep(1.0)  # A is now inside the sleeping run_command
    try:
        await asyncio.wait_for(session_b(), timeout=2.0)
        return False  # B was served while A ran: loop not blocked
    except asyncio.TimeoutError:
        return True
    finally:
        task_a.cancel()
