"""Tests for the blocking MCP client manager over stdio and HTTP."""

import contextlib
import gc
import importlib.util
import os
import signal
import socket
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession

from mcp_client import manager as manager_module
from mcp_client.manager import (
    STARTUP_TIMEOUT,
    MCPClientError,
    MCPClientManager,
    child_environment,
    split_command,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HELLO = f"{sys.executable} tests/fixtures/hello_server.py"
ODD = f"{sys.executable} tests/fixtures/odd_server.py"
PAGED = f"{sys.executable} tests/fixtures/paged_server.py"
SLOW_INIT = f"{sys.executable} tests/fixtures/slow_init_server.py"

PROBE_SERVER = '''\
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("probe")


@mcp.tool()
def probe() -> str:
    """List env var names containing API_KEY, any letter case."""
    return repr(sorted(k for k in os.environ if "API_KEY" in k.upper()))


if __name__ == "__main__":
    mcp.run()
'''

SLEEP_SERVER = '''\
import asyncio

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("sleepy")


@mcp.tool()
async def sleep(seconds: float) -> str:
    """Sleep for the given number of seconds."""
    await asyncio.sleep(seconds)
    return f"slept {seconds:g}"


if __name__ == "__main__":
    mcp.run()
'''

PING_SERVER = '''\
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ping")


@mcp.tool()
def ping() -> str:
    """Reply pong."""
    return "pong"


if __name__ == "__main__":
    mcp.run()
'''

PID_SERVER = '''\
import os
import sys

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("pid")


@mcp.tool()
def pid() -> int:
    """Report this server's process id."""
    return os.getpid()


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    mcp.run()
'''

HANG_SERVER = """\
import os
import sys
import time

if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    time.sleep(3600)
"""


def _serve_http(fixture_name: str) -> tuple[str, Any]:
    """Serve a fixture's app over streamable HTTP on an ephemeral port."""
    import uvicorn

    path = FIXTURES / fixture_name
    spec = importlib.util.spec_from_file_location(fixture_name[:-3], path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    app = module.mcp.streamable_http_app()
    endpoint = next(
        route.path
        for route in app.routes
        if getattr(route, "path", "").endswith("mcp")
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("uvicorn did not start within 10 s")
    port = server.servers[0].sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}{endpoint}", server


def _write_server(tmp_path: Path, source: str) -> str:
    """Write a throwaway server script and return its path."""
    path = tmp_path / "throwaway_server.py"
    path.write_text(source, encoding="utf-8")
    return str(path)


@contextlib.contextmanager
def _connected(
    method: str, target: str, **kwargs: Any
) -> Iterator[MCPClientManager]:
    """Build a manager, connect it to the target and always close it."""
    manager = MCPClientManager(**kwargs)
    try:
        getattr(manager, method)(target)
        yield manager
    finally:
        manager.close()


def test_stdio_lists_tools_with_names_and_order() -> None:
    # Catches: losing the server's parameter order or schema details.
    with _connected("connect_stdio", HELLO) as manager:
        tools = manager.list_tools()
        assert [t.name for t in tools] == ["add"]
        assert tools[0].python_name == "add"
        assert tools[0].parameter_order == ("a", "b")
        assert list(tools[0].input_schema["properties"]) == ["a", "b"]


def test_stdio_keeps_wire_names_and_derives_python_names() -> None:
    # Catches: renaming the wire names or misderiving python names.
    with _connected("connect_stdio", ODD) as manager:
        pairs = {(t.name, t.python_name) for t in manager.list_tools()}
        assert pairs == {
            ("run-tests", "run_tests"),
            ("2sum", "_2sum"),
            ("final_answer", "mcp_final_answer"),
            ("pick-color", "pick_color"),
            ("slow-mo", "slow_mo"),
            ("bad-widget", "bad_widget"),
            ("huge-log", "huge_log"),
        }


def test_call_tool_returns_the_sdk_result() -> None:
    # Catches: wrapping or reshaping the SDK's CallToolResult.
    with _connected("connect_stdio", HELLO) as manager:
        result = manager.call_tool("add", {"a": 1, "b": 2})
        assert result.isError is False
        assert result.content[0].text == "3"


def test_child_environment_drops_api_keys_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: leaking key variables to children or dropping safe ones.
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("groq_api_key", "y")
    env = child_environment()
    assert "OPENROUTER_API_KEY" not in env
    assert "groq_api_key" not in env
    assert "PATH" in env
    assert "HOME" in env
    assert env is not os.environ


def test_stdio_child_sees_no_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the spawned server inheriting key variables in practice.
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("groq_api_key", "y")
    server = _write_server(tmp_path, PROBE_SERVER)
    with _connected("connect_stdio", f"{sys.executable} {server}") as manager:
        result = manager.call_tool("probe", {})
        assert result.content[0].text == "[]"


def test_split_command_replaces_python_with_the_running_interpreter() -> None:
    # Catches: a bare python word not mapping to this interpreter.
    assert split_command("python -m pkg 'a b'") == [
        sys.executable,
        "-m",
        "pkg",
        "a b",
    ]
    assert split_command("/usr/bin/python3 -m pkg") == [
        sys.executable,
        "-m",
        "pkg",
    ]
    assert split_command("uv run server") == ["uv", "run", "server"]


def test_python_word_in_the_command_starts_the_server() -> None:
    # Catches: spawning on a literal python word failing outright.
    with _connected(
        "connect_stdio", "python tests/fixtures/hello_server.py"
    ) as manager:
        assert [t.name for t in manager.list_tools()] == ["add"]


def test_http_connects_to_the_streamable_endpoint() -> None:
    # Catches: the HTTP transport path regressing independently.
    url, server = _serve_http("hello_server.py")
    try:
        with _connected("connect_http", url) as manager:
            assert [t.name for t in manager.list_tools()] == ["add"]
            result = manager.call_tool("add", {"a": 2, "b": 3})
            assert result.content[0].text == "5"
    finally:
        server.should_exit = True


def test_http_retries_once_with_the_mcp_suffix() -> None:
    # Catches: losing the single /mcp retry that finds the endpoint.
    url, server = _serve_http("hello_server.py")
    try:
        with _connected("connect_http", url.removesuffix("/mcp")) as manager:
            assert [t.name for t in manager.list_tools()] == ["add"]
    finally:
        server.should_exit = True


def test_http_retry_keeps_the_query_and_hits_the_path() -> None:
    # Catches: the /mcp retry landing in the query string instead of
    # the URL path, so the retried request 404s the same way.
    url, server = _serve_http("hello_server.py")
    try:
        base = url.removesuffix("/mcp")
        with _connected("connect_http", f"{base}?example=1") as manager:
            result = manager.call_tool("add", {"a": 1, "b": 2})
            assert result.content[0].text == "3"
    finally:
        server.should_exit = True


def test_http_mcp_path_with_a_query_is_not_doubled() -> None:
    # Catches: a query after /mcp pushing the suffix into the query.
    manager = MCPClientManager()
    try:
        with pytest.raises(MCPClientError) as excinfo:
            manager.connect_http("http://127.0.0.1:1/mcp?example=1")
    finally:
        manager.close()
    message = str(excinfo.value)
    assert "/mcp/mcp" not in message
    assert "example=1/mcp" not in message


def test_http_url_already_ending_in_mcp_is_not_doubled() -> None:
    # Catches: an unconditional /mcp append producing /mcp/mcp.
    manager = MCPClientManager()
    try:
        start = time.monotonic()
        with pytest.raises(MCPClientError) as excinfo:
            manager.connect_http("http://127.0.0.1:1/mcp")
        elapsed = time.monotonic() - start
    finally:
        manager.close()
    message = str(excinfo.value)
    assert "http://127.0.0.1:1/mcp" in message
    assert "/mcp/mcp" not in message
    assert elapsed < STARTUP_TIMEOUT + 5.0


def test_http_does_not_retry_the_same_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a doomed identical retry for /mcp?query on a dead server.
    attempts: list[str] = []

    async def failing(
        self: MCPClientManager, kind: str, target: str
    ) -> tuple[contextlib.AsyncExitStack, ClientSession]:
        attempts.append(target)
        raise ConnectionError("down")

    monkeypatch.setattr(MCPClientManager, "_open_once", failing)
    manager = MCPClientManager()
    try:
        with pytest.raises(MCPClientError) as info:
            manager.connect_http("http://127.0.0.1:9/mcp?x=1")
    finally:
        manager.close()
    assert attempts == ["http://127.0.0.1:9/mcp?x=1"]
    assert "cannot connect to http://127.0.0.1:9/mcp?x=1" in str(info.value)


def test_http_retry_to_a_different_url_still_happens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the no-retry guard swallowing a retry that would change
    # the URL.
    attempts: list[str] = []

    async def failing(
        self: MCPClientManager, kind: str, target: str
    ) -> tuple[contextlib.AsyncExitStack, ClientSession]:
        attempts.append(target)
        raise ConnectionError("down")

    monkeypatch.setattr(MCPClientManager, "_open_once", failing)
    manager = MCPClientManager()
    try:
        with pytest.raises(MCPClientError) as info:
            manager.connect_http("http://127.0.0.1:9/mcp/")
    finally:
        manager.close()
    assert attempts == ["http://127.0.0.1:9/mcp/", "http://127.0.0.1:9/mcp"]
    assert "cannot reach http://127.0.0.1:9/mcp" in str(info.value)


def test_http_trailing_slash_is_not_doubled() -> None:
    # Catches: a trailing slash doubling into //mcp on the retry.
    manager = MCPClientManager()
    try:
        start = time.monotonic()
        with pytest.raises(MCPClientError) as excinfo:
            manager.connect_http("http://127.0.0.1:1/")
        elapsed = time.monotonic() - start
    finally:
        manager.close()
    message = str(excinfo.value)
    assert "http://127.0.0.1:1/mcp" in message
    assert "//mcp" not in message
    assert elapsed < STARTUP_TIMEOUT + 5.0


def test_slow_tool_times_out_with_a_clear_error(tmp_path: Path) -> None:
    # Catches: a bridge without the inner timeout hanging on slow tools.
    server = _write_server(tmp_path, SLEEP_SERVER)
    with _connected(
        "connect_stdio", f"{sys.executable} {server}", timeout=0.5
    ) as manager:
        start = time.monotonic()
        with pytest.raises(MCPClientError, match="timed out"):
            manager.call_tool("sleep", {"seconds": 5})
        assert time.monotonic() - start < 4.0


def test_call_tool_timeout_override_can_exceed_the_manager_timeout(
    tmp_path: Path,
) -> None:
    # Catches: an override above manager+2 dying on the SDK's own timeout.
    server = _write_server(tmp_path, SLEEP_SERVER)
    with _connected(
        "connect_stdio", f"{sys.executable} {server}", timeout=0.5
    ) as manager:
        result = manager.call_tool("sleep", {"seconds": 3}, timeout=5)
        assert result.isError is False
        assert result.content[0].text == "slept 3"


def test_call_tool_timeout_override_fires_early(tmp_path: Path) -> None:
    # Catches: an override shorter than the session default not firing early.
    server = _write_server(tmp_path, SLEEP_SERVER)
    with _connected(
        "connect_stdio", f"{sys.executable} {server}", timeout=10
    ) as manager:
        start = time.monotonic()
        with pytest.raises(MCPClientError, match="timed out after 0.5 s"):
            manager.call_tool("sleep", {"seconds": 5}, timeout=0.5)
        assert time.monotonic() - start < 4.0


def test_unknown_tool_raises_and_the_manager_keeps_working() -> None:
    # Catches: a failed tool call wedging the shared session.
    with _connected("connect_stdio", HELLO) as manager:
        with pytest.raises(MCPClientError, match="nope"):
            manager.call_tool("nope", {})
        result = manager.call_tool("add", {"a": 1, "b": 1})
        assert result.content[0].text == "2"


def test_resources_and_prompts_are_best_effort() -> None:
    # Catches: hard failures on servers without resources or prompts.
    with _connected("connect_stdio", HELLO) as manager:
        assert manager.list_resources() == []
        assert manager.list_prompts() == []
    with _connected("connect_stdio", ODD) as manager:
        assert [str(r.uri) for r in manager.list_resources()] == [
            "odd://status"
        ]
        assert [p.name for p in manager.list_prompts()] == ["greet"]


def test_discovery_follows_cursors_on_all_three_lists() -> None:
    # Catches: discovery silently dropping page two of any list.
    with _connected("connect_stdio", PAGED) as manager:
        assert [t.name for t in manager.list_tools()] == ["first", "second"]
        assert [str(r.uri) for r in manager.list_resources()] == [
            "paged://first",
            "paged://second",
        ]
        assert [p.name for p in manager.list_prompts()] == ["first", "second"]


def test_repeated_cursor_terminates_discovery_without_hanging() -> None:
    # Catches: a server echoing its cursor hanging discovery until the
    # bridge timeout instead of stopping on an already-seen cursor.
    with _connected(
        "connect_stdio", f"{PAGED} repeat", timeout=5.0
    ) as manager:
        start = time.monotonic()
        assert {t.name for t in manager.list_tools()} == {"first"}
        assert {str(r.uri) for r in manager.list_resources()} == {
            "paged://first"
        }
        assert {p.name for p in manager.list_prompts()} == {"first"}
        assert time.monotonic() - start < 5.0


def test_tool_without_properties_gives_empty_order(tmp_path: Path) -> None:
    # Catches: crashing or inventing parameters without properties.
    server = _write_server(tmp_path, PING_SERVER)
    with _connected("connect_stdio", f"{sys.executable} {server}") as manager:
        (tool,) = manager.list_tools()
        assert tool.parameter_order == ()
        assert tool.input_schema.get("properties", {}) == {}


def test_close_is_idempotent_and_safe_before_connect() -> None:
    # Catches: a double close raising or closing a never-opened manager.
    MCPClientManager().close()
    with _connected("connect_stdio", HELLO) as manager:
        manager.close()
        manager.close()


def test_connect_failure_raises_a_clear_error() -> None:
    # Catches: a failed spawn hanging or hiding its error from the caller.
    manager = MCPClientManager()
    try:
        start = time.monotonic()
        with pytest.raises(MCPClientError, match="missing_server.py"):
            manager.connect_stdio(f"{sys.executable} tests/missing_server.py")
        assert time.monotonic() - start < STARTUP_TIMEOUT + 5.0
    finally:
        manager.close()


def test_two_managers_reach_two_servers_at_once() -> None:
    # Catches: manager state leaking between independent instances.
    with (
        _connected("connect_stdio", HELLO) as hello,
        _connected("connect_stdio", ODD) as odd,
    ):
        assert [t.name for t in hello.list_tools()] == ["add"]
        assert {t.name for t in odd.list_tools()} == {
            "run-tests",
            "2sum",
            "final_answer",
            "pick-color",
            "slow-mo",
            "bad-widget",
            "huge-log",
        }


def test_methods_before_connect_raise_not_connected() -> None:
    # Catches: methods silently running without an opened session.
    manager = MCPClientManager()
    try:
        with pytest.raises(MCPClientError, match="not connected"):
            manager.list_tools()
        with pytest.raises(MCPClientError, match="not connected"):
            manager.list_resources()
        with pytest.raises(MCPClientError, match="not connected"):
            manager.list_prompts()
        with pytest.raises(MCPClientError, match="not connected"):
            manager.call_tool("add", {})
    finally:
        manager.close()


def test_second_connect_is_refused_and_keeps_the_session() -> None:
    # Catches: a reconnect tearing down the working session.
    with _connected("connect_stdio", HELLO) as manager:
        with pytest.raises(MCPClientError, match="already connected"):
            manager.connect_stdio(HELLO)
        assert [t.name for t in manager.list_tools()] == ["add"]


def _alive(pid: int) -> bool:
    """Return whether the process still exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_pid_gone(pid: int, seconds: float = 5.0) -> None:
    """Poll until the process is gone or fail the test."""
    deadline = time.monotonic() + seconds
    while True:
        if not _alive(pid):
            return
        if time.monotonic() > deadline:
            pytest.fail(f"child {pid} alive {seconds} s after close()")
        time.sleep(0.05)


def test_close_terminates_the_stdio_child(tmp_path: Path) -> None:
    # Catches: a close that abandons the loop and leaves the child alive.
    server = _write_server(tmp_path, PID_SERVER)
    pid_file = tmp_path / "pid.txt"
    manager = MCPClientManager()
    try:
        manager.connect_stdio(f"{sys.executable} {server} {pid_file}")
        pid = int(pid_file.read_text(encoding="utf-8"))
        manager.close()
        _wait_pid_gone(pid)
    finally:
        manager.close()


def _send_sigint_once_file_appears(path: Path) -> None:
    """Interrupt this process once the marker file shows up."""
    deadline = time.monotonic() + 5.0
    while not path.exists():
        if time.monotonic() > deadline:
            return
        time.sleep(0.02)
    os.kill(os.getpid(), signal.SIGINT)


def test_interrupted_startup_unwinds_and_kills_the_child(
    tmp_path: Path,
) -> None:
    # Catches: Ctrl+C during startup leaving the stdio child alive with
    # the opener waiting forever on a stop event that never fires.
    pid_file = tmp_path / "pid.txt"
    manager = MCPClientManager()
    try:
        interrupter = threading.Thread(
            target=_send_sigint_once_file_appears, args=(pid_file,)
        )
        interrupter.start()
        with pytest.raises(KeyboardInterrupt):
            manager.connect_stdio(f"{SLOW_INIT} {pid_file}")
        interrupted_at = time.monotonic()
        interrupter.join()
        # The unwind must happen before the interrupt surfaces: the
        # opener released the child already, without waiting for close.
        pid = int(pid_file.read_text(encoding="utf-8"))
        _wait_pid_gone(pid)
        manager.close()
        # A wedged close would wait out STARTUP_TIMEOUT + 5 here.
        assert time.monotonic() - interrupted_at < 5.0
        assert not manager._thread.is_alive()
    finally:
        manager.close()
    manager.close()  # a second close must stay a no-op


def test_connect_timeout_leaves_no_child_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a startup timeout orphaning the spawned server process.
    monkeypatch.setattr(manager_module, "STARTUP_TIMEOUT", 1.0)
    server = _write_server(tmp_path, HANG_SERVER)
    pid_file = tmp_path / "pid.txt"
    manager = MCPClientManager()
    try:
        start = time.monotonic()
        with pytest.raises(MCPClientError, match="timed out"):
            manager.connect_stdio(f"{sys.executable} {server} {pid_file}")
        assert time.monotonic() - start < 6.0
        deadline = time.monotonic() + 5.0
        while not pid_file.exists():
            if time.monotonic() > deadline:
                pytest.fail("server never wrote its pid file")
            time.sleep(0.05)
        pid = int(pid_file.read_text(encoding="utf-8"))
        assert not _alive(pid), "child must be gone before the timeout"
    finally:
        manager.close()
    _wait_pid_gone(pid)


def test_http_connect_timeout_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a retry inside a holder task already being torn down.
    monkeypatch.setattr(manager_module, "STARTUP_TIMEOUT", 1.0)
    attempts: list[str] = []
    original = manager_module.MCPClientManager._open_once

    async def counting(self: Any, kind: str, target: str) -> Any:
        attempts.append(target)
        return await original(self, kind, target)

    monkeypatch.setattr(
        manager_module.MCPClientManager, "_open_once", counting
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    try:
        manager = MCPClientManager()
        try:
            start = time.monotonic()
            with pytest.raises(MCPClientError, match="timed out"):
                manager.connect_http(url)
            assert time.monotonic() - start < 6.0
        finally:
            manager.close()
        assert attempts == [url]
    finally:
        listener.close()


def test_connect_after_close_fails_fast() -> None:
    # Catches: scheduling connect work on a manager that was closed.
    manager = MCPClientManager()
    manager.close()
    start = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(MCPClientError, match="closed"):
            manager.connect_stdio(HELLO)
        assert time.monotonic() - start < 1.0
        gc.collect()
