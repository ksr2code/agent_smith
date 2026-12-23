"""The tests start the CLI and check its output and Worker cleanup."""

import os
import select
import signal
import subprocess
import sys
from pathlib import Path

import pytest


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


@pytest.mark.parametrize(
    ("option", "target"),
    [
        ("--mcp-stdio", "python mcp_tools_mbpp.py"),
        ("--mcp-server", "https://example.invalid/mcp"),
    ],
)
def test_reserved_mcp_options_warn_and_keep_cli_running(
    option: str, target: str, tmp_path: Path
) -> None:
    # The CLI must warn and keep running when users request MCP tools.
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    result = _run_sandbox(
        option, target, str(config), user_input='final_answer("42")\nexit\n'
    )
    assert result.returncode == 0, result.stderr
    # The CLI accepts the option but has no MCP client yet.
    assert "No connection was attempted." in result.stderr
    assert "Continuing without MCP tools." in result.stderr
    assert result.stdout == "sandbox> [final_answer] 42\nsandbox> "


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
