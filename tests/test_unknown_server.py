"""An unknown server's odd tools work unchanged on both transports (T27).

Every case runs twice: stdio through the client manager the other
tests use, and streamable HTTP through the shared HTTP server helper.
"""

import contextlib
import keyword
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_mcp_client import _serve_http

from contracts import ToolArguments
from mcp_client.dispatcher import ToolDispatcher
from mcp_client.formatting import DEFAULT_CAP, format_tool_result
from mcp_client.manager import MCPClientError, MCPClientManager
from mcp_client.manual import generate_manual
from mcp_client.stubs import build_stubs
from models import SandboxConfig
from sandbox.config import load_config
from sandbox.process import SandboxProcess

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "odd_server.py"
ODD = f"{sys.executable} {FIXTURE}"
CFG = SandboxConfig(
    authorized_imports=["math", "math.*", "json"],
    allowed_directories=["/testbed", "/tmp/agent"],
    max_execution_time_seconds=30,
    max_memory_mb=512,
)


@contextlib.contextmanager
def _stdio(**kwargs: Any) -> Iterator[MCPClientManager]:
    """Connect a fresh manager to the odd fixture over stdio."""
    manager = MCPClientManager(**kwargs)
    try:
        manager.connect_stdio(ODD)
        yield manager
    finally:
        manager.close()


@contextlib.contextmanager
def _http(**kwargs: Any) -> Iterator[MCPClientManager]:
    """Connect a fresh manager to the odd fixture over streamable HTTP."""
    url, server = _serve_http("odd_server.py")
    try:
        manager = MCPClientManager(**kwargs)
        try:
            manager.connect_http(url)
            yield manager
        finally:
            manager.close()
    finally:
        server.should_exit = True


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_stubs_for_the_odd_tools_are_valid_identifiers(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: odd wire names deriving to invalid or colliding stubs.
    with connect() as manager:
        tools = manager.list_tools()
        stubs = build_stubs(tools, lambda name, arguments: None)
    names = list(stubs)
    assert names == [tool.python_name for tool in tools]
    assert all(name.isidentifier() for name in names)
    assert not any(keyword.iskeyword(name) for name in names)
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_the_manual_lists_every_odd_tool_with_its_parameters(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: an unknown server rendering an incomplete manual.
    with connect() as manager:
        tools = manager.list_tools()
        resources = manager.list_resources()
        prompts = manager.list_prompts()
    lines = generate_manual(tools, resources, prompts, CFG).splitlines()
    expected = (
        (
            "- `run_tests(command)` — Run a shell command and return its"
            " output. (MCP `run-tests`)"
        ),
        ("- `_2sum(a, b)` — Add two integers the odd way. (MCP `2sum`)"),
        (
            "- `mcp_final_answer(value)` — Pretend to submit an answer."
            " (MCP `final_answer`)"
        ),
        (
            '- `pick_color(color, shade="dark", count=1)` — Pick a'
            " colour with an optional shade and count. (MCP `pick-color`)"
        ),
        (
            "- `slow_mo(seconds)` — Sleep for the given number of"
            " seconds. (MCP `slow-mo`)"
        ),
        ("- `bad_widget()` — Always raise. (MCP `bad-widget`)"),
        (
            "- `huge_log()` — Return far more text than the tool-payload"
            " cap. (MCP `huge-log`)"
        ),
        "  - color: str",
        "  - shade: str",
        "  - count: int",
        "  - seconds: float",
    )
    for line in expected:
        assert line in lines


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_the_slow_tool_times_out_with_a_clear_error(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: a slow unknown tool hanging the client instead of a
    # timeout error.
    with connect(timeout=0.5) as manager:
        start = time.monotonic()
        with pytest.raises(MCPClientError, match="timed out"):
            manager.call_tool("slow-mo", {"seconds": 5})
        assert time.monotonic() - start < 4.0


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_the_raising_tool_yields_the_error_marker_once(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: a raising unknown tool surfacing without or with two
    # `[TOOL ERROR]` marks (protocol §1: the parent prefixes once).
    with connect() as manager:
        tools = manager.list_tools()
        dispatcher = ToolDispatcher(manager, tools)
        deadline = time.monotonic() + 30.0
        reply = dispatcher.call(
            "bad-widget", ToolArguments(values={}), deadline=deadline
        )
        assert reply.is_error is True
        assert "[TOOL ERROR]" not in reply.text
        parent = SandboxProcess(load_config(None), tools, dispatcher)
        try:
            marked = parent._call_tool(
                {"call_id": 1, "name": "bad-widget", "arguments": {}},
                call_ids=set(),
                task_deadline=deadline,
            )
        finally:
            parent.shutdown()
    assert marked.is_error is True
    assert marked.text.count("[TOOL ERROR]") == 1
    assert marked.text == "[TOOL ERROR] " + reply.text


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_the_huge_tool_output_is_truncated_at_the_cap(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: a huge unknown tool result flooding the model or losing
    # the truncation note.
    with connect() as manager:
        result = manager.call_tool("huge-log", {})
    body = result.content[0].text
    assert len(body) > DEFAULT_CAP
    formatted = format_tool_result(result)
    assert len(formatted) <= DEFAULT_CAP
    assert formatted[:5] == "xxxxx"
    assert formatted.endswith(" chars]")
    head, _sep, last = formatted.rpartition("\n")
    assert last.startswith("[truncated ") and last.endswith(" chars]")
    dropped = int(last[len("[truncated ") : -len(" chars]")])
    assert dropped == len(body) - len(head)


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_optional_parameters_are_callable_with_a_subset(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: an optional-parameter tool rejecting partial calls or
    # ignoring its defaults.
    with connect() as manager:
        tools = manager.list_tools()
        dispatcher = ToolDispatcher(manager, tools)
        reply = dispatcher.call(
            "pick-color",
            ToolArguments(values={"color": "teal"}),
            deadline=time.monotonic() + 10.0,
        )
    assert reply.is_error is False
    assert reply.text == "teal/dark/1"


@pytest.mark.parametrize("connect", [_stdio, _http], ids=["stdio", "http"])
def test_switching_servers_needs_no_code_change(
    connect: Callable[[], contextlib.AbstractContextManager[MCPClientManager]],
) -> None:
    # Catches: server-specific code needed to run an unknown tool.
    with connect() as manager:
        tools = manager.list_tools()
        dispatcher = ToolDispatcher(manager, tools)
        reply = dispatcher.call(
            "run-tests",
            ToolArguments(values={"command": "echo hi"}),
            deadline=time.monotonic() + 10.0,
        )
    assert reply.is_error is False
    assert reply.text == "ran: echo hi"
