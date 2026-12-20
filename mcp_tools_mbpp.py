"""MBPP MCP tools (T11): the FastMCP server "mbpp-tools"."""

import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from typing import Any, cast

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

mcp = FastMCP("mbpp-tools")

TEST_TIMEOUT_S = 10.0
KEEP_BYTES = 16384
DRAIN_GRACE_S = 1.0
TAIL_CHARS = 2000
_ABANDONED_MARKER = (
    "[output capture stopped early: a background process still "
    "holds the output pipe]"
)


@mcp.tool()
def run_tests(
    code: str,
    test_list: list[str],
    test_imports: list[str] | None = None,
) -> str:
    """Run candidate code plus its tests in a subprocess; returns JSON
    {"success": bool, "output": str}. A 10 s limit applies; output keeps
    the last 2000 characters of captured text, plus a timeout line or
    a capture note when either occurs.
    """
    full = _assemble(code, test_imports, test_list)
    if "\x00" in full:
        message = "ValueError: source code string cannot contain null bytes"
        return json.dumps({"success": False, "output": message})
    tail = bytearray()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", full],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                cwd=workdir,
                env=_child_env(),
            )
        except OSError as exc:
            raise ToolError(f"cannot spawn the interpreter: {exc}") from exc
        try:
            stream = cast(io.BufferedReader, proc.stdout)
            reader = threading.Thread(
                target=_keep_tail, args=(stream, tail), daemon=True
            )
            reader.start()
            timed_out = False
            try:
                proc.wait(timeout=TEST_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            # The group dies on BOTH paths: a clean exit can still leave
            # grandchildren (the orphan rule).
            _kill_group(proc)
        reader.join(DRAIN_GRACE_S)
    abandoned = reader.is_alive()
    output = bytes(tail).decode("utf-8", errors="replace")[-TAIL_CHARS:]
    if abandoned:
        output = (
            f"{output}\n{_ABANDONED_MARKER}" if output else _ABANDONED_MARKER
        )
    if timed_out:
        prefix = f"timed out after {TEST_TIMEOUT_S:g} seconds"
        output = prefix + (f"\n{output}" if output else "")
        return json.dumps({"success": False, "output": output})
    return json.dumps({"success": proc.returncode == 0, "output": output})


def _assemble(
    code: str, test_imports: list[str] | None, test_list: list[str]
) -> str:
    """Concatenate code + imports + asserts exactly like the grader."""
    full = code + "\n"
    if test_imports:
        full += "\n".join(test_imports) + "\n"
    if test_list:
        full += "\n".join(test_list) + "\n"
    return full


def _child_env() -> dict[str, str]:
    """Server env minus every variable whose name mentions api_key."""
    return {k: v for k, v in os.environ.items() if "api_key" not in k.lower()}


def _keep_tail(pipe: io.BufferedReader, tail: bytearray) -> None:
    """Rolling keeper of the stream's last KEEP_BYTES bytes."""
    while True:
        chunk = pipe.read1(4096)
        if not chunk:
            return
        tail[:] = (tail + chunk)[-KEEP_BYTES:]


def _kill_group(proc: subprocess.Popen[Any]) -> None:
    """Kill the child's process group (descendants included); reap."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    try:
        proc.wait(timeout=DRAIN_GRACE_S)
    except subprocess.TimeoutExpired:
        pass


def main() -> None:
    """Serve mbpp-tools: stdio by default, "http" for streamable HTTP."""
    if len(sys.argv) > 1 and sys.argv[1] == "http":
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
