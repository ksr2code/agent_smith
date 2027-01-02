"""The tests start the CLI and check its output and Worker cleanup.
T09 L463-469 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import os
import select
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from test_mcp_client import _serve_http

from mcp_client.manager import MCPClientError, MCPClientManager
from sandbox import cli

HELLO = Path(__file__).resolve().parent / "fixtures" / "hello_server.py"
REPL = Path(__file__).resolve().parent / "fixtures" / "repl_server.py"
SLOW = Path(__file__).resolve().parent / "fixtures" / "slow_server.py"


def _run_sandbox(
    *args: str, user_input: str = ""
) -> subprocess.CompletedProcess[str]:
    """The test starts the installed CLI, which launches a normal Worker."""
    entry_point = Path(sys.executable).with_name("sandbox")
    return _run_command([str(entry_point), *args], user_input)


def _run_cli_with_test_worker(
    code: str,
) -> subprocess.CompletedProcess[str]:
    """The test starts the CLI with a Worker that simulates a failure."""
    # Script that runs in the CLI subprocess.
    cli_process = """
import sys
from sandbox import process
from sandbox.cli import main

# The test runs: python -c <cli_process> <code>
# In -c mode there is no script filename, so Python sets sys.argv[0] to "-c".
# Python executes cli_process as the program itself and omits it from sys.argv.
# The outer code argument arrives at sys.argv[1].
worker_code = sys.argv[1]
process._COMMAND = [sys.executable, "-c", worker_code]
main([])
"""
    # One input line prompts the worker to send its scripted response.
    return _run_command([sys.executable, "-c", cli_process, code], "pass\n")


def _run_command(
    command: list[str], user_input: str
) -> subprocess.CompletedProcess[str]:
    """The test feeds the CLI input and captures its output and exit code."""
    return subprocess.run(
        command,
        input=user_input,
        capture_output=True,
        text=True,
        timeout=15,
        # Keep the exit code on failure so pytest can check it.
        check=False,
    )


def _leak_marker() -> str:
    """A marker for one test's server command line."""
    return f"leak-{uuid.uuid4().hex}"


def _server_gone(marker: str) -> bool:
    """True when no process command line carries the marker."""
    return subprocess.run(["pgrep", "-f", marker], check=False).returncode == 1


def test_default_config() -> None:
    # The CLI must accept EOF without requiring a config file.
    result = _run_sandbox()
    assert result.returncode == 0, result.stderr


def test_config_file(tmp_path: Path) -> None:
    # The Worker must use the file's allowlist and recover after denial.
    path = tmp_path / "custom.json"
    path.write_text('{"authorized_imports": []}', encoding="utf-8")
    result = _run_sandbox(str(path), user_input="import math\nprint(42)\n")
    assert result.returncode == 0, result.stderr
    # The empty import list overrides the default permission to import math.
    assert "module import denied" in result.stdout
    assert result.stdout.endswith("sandbox> 42\nsandbox> ")


def test_stdio_tools_are_callable_in_the_repl() -> None:
    # Catches: stubs that drop keyword arguments instead of mapping them.
    result = _run_sandbox(
        "--mcp-stdio",
        f"{sys.executable} {HELLO}",
        user_input="print(add(6, 7))\nprint(add(a=6, b=7))\nexit\n",
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == "sandbox> 13\nsandbox> 13\nsandbox> "


def test_failed_tool_call_does_not_poison_the_session() -> None:
    # Catches: a failed call wedging the session or double-prefixing
    # the error.
    user_input = "print(add(6))\nprint(add('x', 7))\nprint(add(1, 2))\nexit\n"
    result = _run_sandbox(
        "--mcp-stdio", f"{sys.executable} {HELLO}", user_input=user_input
    )
    entries = result.stdout.split("sandbox> ")[1:]
    assert entries[0] == (
        "[error] RuntimeError: [TOOL ERROR] missing required argument(s): b\n"
    )
    assert entries[1].startswith(
        "[error] RuntimeError: [TOOL ERROR] tool add failed: "
    )
    assert entries[1].count("[TOOL ERROR]") == 1
    assert entries[2] == "3\n"


def test_http_tools_are_callable_in_the_repl() -> None:
    # Catches: the HTTP flag never reaching a live streamable server.
    url, server = _serve_http("hello_server.py")
    try:
        result = _run_sandbox(
            "--mcp-server", url, user_input="print(add(6, 7))\nexit\n"
        )
    finally:
        server.should_exit = True
    assert result.returncode == 0, result.stderr
    assert result.stdout == "sandbox> 13\nsandbox> "


@pytest.mark.parametrize("option", ["--mcp-stdio", "--mcp-server"])
def test_connect_failure_keeps_the_repl_running(
    option: str, tmp_path: Path
) -> None:
    # Catches: a failed connect killing the REPL, keeping the old
    # placeholder banner, or printing the raw target to stderr.
    if option == "--mcp-stdio":
        dead = tmp_path / "dead_server.py"
        dead.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
        target = f"{sys.executable} {dead} --token DEMO_ONLY_STDIO"
    else:
        # Loopback port 1 refuses connections, the pattern the client
        # tests already use; it fails fast, never hangs.
        target = "http://127.0.0.1:1/mcp?token=DEMO_ONLY_HTTP"
    result = _run_sandbox(
        option, target, user_input='final_answer("42")\nexit\n'
    )
    assert result.returncode == 0, result.stderr
    diagnostic = (
        f"sandbox: cannot set up MCP tools: {option}: connection failed."
        " Continuing without MCP tools."
    )
    assert "DEMO_ONLY" not in result.stdout + result.stderr
    if sys.platform.startswith("linux"):
        # The SDK adds nothing to stderr here.
        assert result.stderr == diagnostic + "\n"
    # Another host may print an SDK line; the diagnostic stays one line.
    assert diagnostic in result.stderr.splitlines()
    assert result.stdout == "sandbox> [final_answer] 42\nsandbox> "


@pytest.mark.parametrize(
    ("option", "failing", "error_type", "message", "reason"),
    [
        (
            "--mcp-server",
            "connect_http",
            MCPClientError,
            "cannot connect to {target}: timed out after 30 s",
            "timed out",
        ),
        (
            "--mcp-server",
            "connect_http",
            MCPClientError,
            "cannot connect to {target}: Cancelled via cancel scope 7f00",
            "connection failed",
        ),
        (
            "--mcp-stdio",
            "connect_stdio",
            MCPClientError,
            "cannot connect to {target}: [Errno 2] No such file",
            "connection failed",
        ),
        (
            "--mcp-server",
            "list_tools",
            MCPClientError,
            "lost the session at {target}",
            "connection failed",
        ),
        (
            "--mcp-stdio",
            "connect_stdio",
            RuntimeError,
            "boom at {target}",
            "connection failed",
        ),
    ],
)
def test_connect_failure_diagnostic_omits_the_target(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
    failing: str,
    error_type: type[Exception],
    message: str,
    reason: str,
) -> None:
    # Catches: the raw target or the SDK's exception text reaching
    # stderr, or a failed connect leaving the client open.
    target = "http://h/mcp?token=DEMO_ONLY_UNIT"
    closed: list[MCPClientManager] = []
    real_close = MCPClientManager.close
    connect = "connect_http" if option == "--mcp-server" else "connect_stdio"

    def quiet(self: MCPClientManager, *args: str) -> None:
        return None

    def failing_method(self: MCPClientManager, *args: str) -> None:
        raise error_type(message.format(target=target))

    def record(self: MCPClientManager) -> None:
        # The real close also runs so the loop thread cannot leak.
        closed.append(self)
        real_close(self)

    monkeypatch.setattr(
        MCPClientManager,
        connect,
        failing_method if failing == connect else quiet,
    )
    monkeypatch.setattr(
        MCPClientManager,
        "list_tools",
        failing_method if failing == "list_tools" else quiet,
    )
    monkeypatch.setattr(MCPClientManager, "close", record)

    assert cli._connect_tools(option, target) == (None, [])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"sandbox: cannot set up MCP tools: {option}: {reason}."
        " Continuing without MCP tools.\n"
    )
    assert "DEMO_ONLY_UNIT" not in captured.err
    assert len(closed) == 1


def test_colliding_tool_names_leave_the_repl_without_tools() -> None:
    # Catches: collision detection dropped or only one colliding stub
    # removed.
    result = _run_sandbox(
        "--mcp-stdio", f"{sys.executable} {REPL}", user_input="a_b(1)\nexit\n"
    )
    assert result.returncode == 0, result.stderr
    assert "collides between MCP tools" in result.stderr
    assert "Continuing without MCP tools." in result.stderr
    assert "name 'a_b' is not defined" in result.stdout


@pytest.mark.parametrize(
    ("options", "named", "blank"),
    [
        (("--mcp-stdio", "--mcp-server"), ("--mcp-stdio", "--mcp-server"), ""),
        (("--mcp-stdio",), ("--mcp-stdio",), ""),
        (("--mcp-server",), ("--mcp-server",), ""),
        (("--mcp-stdio",), ("--mcp-stdio",), "   "),
        (("--mcp-server",), ("--mcp-server",), " \t "),
    ],
)
def test_mcp_usage_errors_start_no_server(
    options: tuple[str, ...], named: tuple[str, ...], blank: str
) -> None:
    # Catches: a blank, whitespace-only or doubled option accepted and
    # a server started.
    # A marker of this test only, so another session's server never
    # matches the leak check.
    marker = _leak_marker()
    values = {
        "--mcp-stdio": f"{sys.executable} {HELLO} {marker}",
        "--mcp-server": "http://127.0.0.1:9/mcp",
    }
    args: list[str] = []
    for option in options:
        # The single-option cases pass a blank value; the first case
        # passes both.
        args += [option, blank if len(options) == 1 else values[option]]
    result = _run_sandbox(*args, user_input="exit\n")
    assert result.returncode == 2
    for name in named:
        assert name in result.stderr
    assert _server_gone(marker), "a server survived the usage error"


def test_server_dying_after_init_leaves_the_repl_running() -> None:
    # Catches: a server that dies between connect and list_tools being
    # treated as fatal instead of a continue-without-tools failure.
    fixture = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "die_after_init_server.py"
    )
    result = _run_sandbox(
        "--mcp-stdio",
        f"{sys.executable} {fixture}",
        user_input='final_answer("42")\nexit\n',
    )
    assert result.returncode == 0, result.stderr
    assert "Continuing without MCP tools." in result.stderr
    assert result.stdout == "sandbox> [final_answer] 42\nsandbox> "


def test_interrupt_during_connect_exits_like_the_session(
    tmp_path: Path,
) -> None:
    # Catches: a Ctrl+C inside the connect window dying from the signal
    # with a raw traceback instead of one stderr line and exit 130.
    # The server records its pid in a file, because pgrep -f would also
    # match the CLI's own command line.
    marker = tmp_path / "started"
    entry_point = Path(sys.executable).with_name("sandbox")
    command = (
        f'{sys.executable} -c "import os, sys, time; '
        "open(sys.argv[1], 'w').write(str(os.getpid())); "
        'time.sleep(30)"'
        f" {marker}"
    )
    proc = subprocess.Popen(
        [str(entry_point), "--mcp-stdio", command],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None
    try:
        deadline = time.monotonic() + 10.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "the server never started"
        pid = int(marker.read_text(encoding="utf-8"))
        proc.send_signal(signal.SIGINT)
        _, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.stdin.close()
    # The server check runs before any assertion on stderr, so a
    # stderr difference cannot hide a server that outlived the REPL.
    gone = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not gone:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            gone = True
        else:
            time.sleep(0.1)
    assert gone, "the server outlived the REPL"
    assert proc.returncode == 130, stderr
    assert "Traceback" not in stderr, stderr
    # Group termination is silent on Linux; another host may print an
    # SDK warning before the newline.
    if sys.platform.startswith("linux"):
        assert stderr == "\n"


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupt_during_connect_closes_the_client(
    monkeypatch: pytest.MonkeyPatch, interrupt: type[BaseException]
) -> None:
    # Catches: a client created during a connect that got interrupted
    # and was never closed.
    closed: list[MCPClientManager] = []
    real_close = MCPClientManager.close

    def failing(self: MCPClientManager, command: str) -> None:
        raise interrupt()

    def record(self: MCPClientManager) -> None:
        # The real close also runs so the loop thread cannot leak.
        closed.append(self)
        real_close(self)

    monkeypatch.setattr(MCPClientManager, "connect_stdio", failing)
    monkeypatch.setattr(MCPClientManager, "close", record)
    with pytest.raises(interrupt):
        cli._connect_tools("--mcp-stdio", "python nowhere.py")
    assert len(closed) == 1


def test_server_ends_on_a_nonzero_exit() -> None:
    # Catches: an exit path that abandons the stdio server process.
    # The guest cannot import sys on the default allowlist, so the
    # exit is raised directly, the way test_interrupt_and_system_exit
    # already pins it.
    marker = _leak_marker()
    result = _run_sandbox(
        "--mcp-stdio",
        f"{sys.executable} {HELLO} {marker}",
        user_input="raise SystemExit(3)\n",
    )
    assert result.returncode == 3
    assert _server_gone(marker), "the server outlived the REPL"


def _interrupted_slow_call(
    tmp_path: Path, code: str
) -> tuple[subprocess.Popen[str], str, str]:
    """Run one block on the slow server and SIGINT it mid-call."""
    marker = tmp_path / "started"
    entry_point = Path(sys.executable).with_name("sandbox")
    env = dict(os.environ, REPL_SERVER_MARKER=str(marker))
    proc = subprocess.Popen(
        [str(entry_point), "--mcp-stdio", f"{sys.executable} {SLOW}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None
    try:
        proc.stdin.write(code)
        proc.stdin.flush()
        deadline = time.monotonic() + 10.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "the tool call never started"
        proc.send_signal(signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=10)
    finally:
        proc.kill()
        proc.stdin.close()
    # The server check runs before the caller's assertions, so a
    # different exit or output cannot hide a server that outlived
    # the REPL.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if (
            subprocess.run(
                ["pgrep", "-f", "slow_server.py"], check=False
            ).returncode
            == 1
        ):
            return proc, stdout, stderr
        time.sleep(0.1)
    raise AssertionError("the server outlived the REPL")


def test_interrupt_during_a_tool_call_closes_the_server(
    tmp_path: Path,
) -> None:
    # Catches: a Ctrl+C during an in-flight call orphaning the server.
    # The repl server cannot serve slow (its colliding names leave the
    # REPL without any tools), so the call runs on the slow server.
    proc, _, _ = _interrupted_slow_call(tmp_path, "print(slow(10))\n")
    assert proc.returncode == 130


def test_interrupt_during_a_tool_call_keeps_the_printed_output(
    tmp_path: Path,
) -> None:
    # Catches: a Ctrl+C during an in-flight call discarding the text
    # the block printed before the call. One block prints and then
    # calls slow, so only an interrupt that carries the streamed
    # output can put the text on stdout.
    proc, stdout, stderr = _interrupted_slow_call(
        tmp_path, "print('before'); slow(10)\n"
    )
    assert stdout == "sandbox> before\n"
    assert proc.returncode == 130
    assert "Traceback" not in stderr, stderr
    # Group termination is silent on Linux; another host may print an
    # SDK warning before the newline.
    if sys.platform.startswith("linux"):
        assert stderr == "\n"


@pytest.mark.parametrize(
    ("argument", "error"),
    [
        ("missing.json", "Cannot read sandbox config"),
        ("--unknown", "unrecognized arguments"),
    ],
)
def test_invalid_arguments(argument: str, error: str, tmp_path: Path) -> None:
    # The CLI must identify the bad input and exit with a usage error.
    if argument == "missing.json":
        argument = str(tmp_path / argument)

    result = _run_sandbox(argument)
    # argparse uses exit code 2 for a CLI usage error.
    assert result.returncode == 2
    # Check that stderr contains the expected reason for the failure.
    assert error in result.stderr
    # Check that stderr names the exact path or option passed to the CLI.
    assert argument in result.stderr


def test_python_commands_share_variables() -> None:
    # A new Worker on each line would lose the value of n.
    result = _run_sandbox(user_input="n = 6\nprint(n * 7)\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "sandbox> sandbox> 42\nsandbox> "


def test_final_answer_after_output() -> None:
    # The CLI must separate the answer from output lacking a newline.
    result = _run_sandbox(
        user_input='print("before", end=""); final_answer("42")\n'
    )
    assert result.returncode == 0, result.stderr
    # CLI stdout
    # sandbox> before
    # [final_answer] 42
    # sandbox>
    assert result.stdout == "sandbox> before\n[final_answer] 42\nsandbox> "


def test_execution_error_preserves_output_and_variables() -> None:
    # An error must preserve both earlier output and the variable n.
    result = _run_sandbox(
        user_input='n = 7; print("before"); 1 / 0\nprint(n)\n'
    )
    assert result.returncode == 0, result.stderr
    # CLI stdout
    # sandbox> before
    # [error] ZeroDivisionError: division by zero
    # sandbox> 7
    # sandbox>
    assert result.stdout == (
        "sandbox> before\n[error] ZeroDivisionError: division by zero\n"
        "sandbox> 7\nsandbox> "
    )


def test_execution_timeout_prints_status(tmp_path: Path) -> None:
    # The CLI must show the timeout reason and return to the prompt.
    config = tmp_path / "short_execution.json"
    config.write_text('{"max_execution_time_seconds": 1}', encoding="utf-8")
    result = _run_sandbox(str(config), user_input="while True: pass\n")
    assert result.returncode == 0, result.stderr
    # CLI stdout (the timeout message is one line)
    # sandbox> [timeout] execution timed out. The returned stdout contains only
    # the output the parent received before the timeout. Worker variables were
    # reset.
    # sandbox>
    assert result.stdout.startswith("sandbox> [timeout] execution timed out.")
    assert result.stdout.endswith("Worker variables were reset.\nsandbox> ")


def test_worker_exit_prints_status_and_preserves_output() -> None:
    # The CLI must show output received before the Worker exited.
    code = """
import os
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
print('{"v":1,"type":"stdout","exec_id":1,"text":"before"}', flush=True)
# Exit right after sending 'before', before sending a result message.
os._exit(7)
"""
    result = _run_cli_with_test_worker(code)
    assert result.returncode == 0, result.stderr
    # CLI stdout
    # sandbox> before
    # [killed] worker exited: variables were reset
    # sandbox>
    assert result.stdout == (
        "sandbox> before\n"
        "[killed] worker exited: variables were reset\n"
        "sandbox> "
    )


def test_exit_stops_reading_input() -> None:
    # The CLI must stop before sending print(42) to the Worker.
    result = _run_sandbox(user_input="  exit  \nprint(42)\n")
    # "exit" ends the CLI normally with exit code 0.
    assert result.returncode == 0, result.stderr
    # The CLI prints the prompt before reading "exit", then stops reading.
    # No user code runs, so stdout contains only the prompt.
    assert result.stdout == "sandbox> "
    # Normal exit produces no error output.
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("code", "exit_code"),
    [("raise KeyboardInterrupt", 130), ("raise SystemExit(3)", 3)],
)
def test_interrupt_and_system_exit(code: str, exit_code: int) -> None:
    # The CLI must preserve the exit code and skip later input.
    result = _run_sandbox(user_input=f"{code}\nprint(42)\n")
    assert result.returncode == exit_code
    # Both cases exit before print(42) runs, so stdout has only the prompt.
    assert result.stdout.strip() == "sandbox>"
    # In cli.main(), print(file=sys.stderr) writes one newline on Ctrl+C.
    # SystemExit(3) leaves stderr empty. Both cases should show no traceback.
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("code", "exit_code"),
    [("raise KeyboardInterrupt", 130), ("raise SystemExit(3)", 3)],
)
def test_cli_shows_output_before_worker_interrupt(
    code: str, exit_code: int
) -> None:
    # The CLI prints earlier Worker output once and skips the next command.
    result = _run_sandbox(user_input=f"print('before'); {code}\nprint(7)\n")
    assert result.stdout == "sandbox> before\n"
    assert result.returncode == exit_code
    assert "Traceback" not in result.stderr


def test_protocol_failure_reports_partial_output() -> None:
    # A malformed reply must preserve output received before the error.
    code = """
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
print('{"v":1,"type":"stdout","exec_id":1,"text":"before"}', flush=True)
print('invalid JSON', flush=True)
"""
    result = _run_cli_with_test_worker(code)
    assert result.returncode == 1
    assert result.stdout == "sandbox> before\n"
    assert result.stderr == "sandbox: invalid worker message\n"


def test_pasted_function_and_call() -> None:
    # _read_code() reads one line at a time from the CLI's stdin.
    # After each read it joins all saved lines for _needs_more_input().
    # Line 1: exec returns None (missing function body). Keep reading.
    # Lines 2 and 3: single returns None (block still open). Keep reading.
    # Line 4: single raises SyntaxError at the dedented print(f()).
    # _needs_more_input() returns False, so _read_code() returns all four.
    result = _run_sandbox(
        user_input="def f():\n    n = 6\n    return n * 7\nprint(f())\n"
    )
    assert result.returncode == 0, result.stderr
    assert "[error]" not in result.stdout
    assert result.stdout.endswith("42\nsandbox> ")


def test_multiline_expression_and_blank_line() -> None:
    # The CLI must accept a blank line inside an open parenthesis.
    result = _run_sandbox(user_input="n = (6\n\n * 7)\nprint(n)\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "sandbox> ... ... sandbox> 42\nsandbox> "


def test_multiline_eof() -> None:
    # single mode waits for a blank line after the indented if body.
    # EOF arrives first, so _read_code() submits the two saved lines.
    result = _run_sandbox(user_input="if True:\n    print(42)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("42\nsandbox> ")


def test_syntax_error_does_not_consume_next_command() -> None:
    # Line 2 ("bad") has no indent after "if True:", so the Worker
    # reports IndentationError. The CLI then runs print(7) separately.
    result = _run_sandbox(user_input="if True:\nbad\nprint(7)\n")
    assert result.returncode == 0, result.stderr
    assert "IndentationError" in result.stdout
    assert result.stdout.endswith("sandbox> 7\nsandbox> ")


def test_ascii_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    # The new CLI inherits ASCII for Python's standard streams.
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    # r preserves the backslash so the Worker interprets \u4e2d.
    # The CLI escapes the resulting character and still runs print(7).
    result = _run_sandbox(user_input=r'print("\u4e2d")' + "\nprint(7)\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "sandbox> \\u4e2d\nsandbox> 7\nsandbox> "


def test_closed_stdout() -> None:
    # A downstream program can close the pipe before the first prompt.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    with os.fdopen(write_fd, "wb") as output:
        result = subprocess.run(
            [Path(sys.executable).with_name("sandbox")],
            stdin=subprocess.DEVNULL,
            check=False,
            stdout=output,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    assert result.returncode == 1
    assert result.stderr == b""


@pytest.mark.parametrize("during_execution", [False, True])
def test_sigint_stops_worker(during_execution: bool) -> None:
    # Send Ctrl+C to the CLI at the prompt or during Worker execution.
    script = """
import sys
from sandbox.cli import main
from sandbox.process import SandboxProcess

start = SandboxProcess.start
decode = SandboxProcess._decode_event

# Start the real Worker and report its PID so pytest can check cleanup.
def record_pid(parent):
    first = parent._proc is None
    start(parent)
    if first:
        print(parent._proc.pid, file=sys.stderr, flush=True)

# Decode normally and report "running" when the Worker first prints.
def record_output(parent, line):
    message = decode(parent, line)
    if message["type"] == "stdout":
        print("running", file=sys.stderr, flush=True)
    return message

# Install both wrappers only inside this CLI subprocess.
SandboxProcess.start = record_pid
SandboxProcess._decode_event = record_output
main([])
"""
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # Keep test-side pipe reads unbuffered so select sees pending bytes.
        bufsize=0,
    ) as cli:
        assert cli.stdin and cli.stdout and cli.stderr
        try:
            # Wait up to five seconds for stdout to become readable.
            # The prompt has nine bytes and ends with a space.
            assert select.select([cli.stdout], [], [], 5)[0]
            assert cli.stdout.read(9) == b"sandbox> "
            pid = int(cli.stderr.readline())
            if during_execution:
                cli.stdin.write(
                    b"if True:\n    print(1)\n    while True: pass\n\n"
                )
                # Wait for the "running" marker before sending Ctrl+C.
                assert select.select([cli.stderr], [], [], 5)[0]
                assert cli.stderr.readline() == b"running\n"
            cli.send_signal(signal.SIGINT)
            # Drain stdout and stderr, then verify the CLI exits with 130.
            _, stderr = cli.communicate(timeout=5)
            assert cli.returncode == 130, stderr
            assert b"Traceback" not in stderr
            # Signal 0 checks the Worker PID without sending a signal.
            # ProcessLookupError confirms the Worker is gone.
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            # Force-stop the CLI if a failed assertion left it running.
            if cli.poll() is None:
                cli.kill()
