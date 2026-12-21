"""Run the installed sandbox command through worker startup and shutdown."""

import subprocess
import sys
from pathlib import Path

import pytest


def _run_sandbox(
    *args: str, user_input: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run the installed sandbox command with the normal worker."""
    entry_point = Path(sys.executable).with_name("sandbox")
    return _run_command([str(entry_point), *args], user_input)


def _run_cli_with_test_worker(
    code: str,
) -> subprocess.CompletedProcess[str]:
    """Run the CLI with a worker that simulates a specific failure."""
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
    """Send input to the CLI and capture its output and exit code."""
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
    result = _run_sandbox()
    assert result.returncode == 0, result.stderr


def test_config_file(tmp_path: Path) -> None:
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
    if argument == "missing.json":
        argument = str(tmp_path / argument)

    result = _run_sandbox(argument)
    # argparse uses exit code 2 for a CLI usage error.
    assert result.returncode == 2
    # Check that stderr contains the expected reason for the failure.
    assert error in result.stderr
    # Check that stderr names the exact path or option passed to the CLI.
    assert argument in result.stderr


def test_interactive_entries_share_variables() -> None:
    result = _run_sandbox(user_input="n = 6\nprint(n * 7)\n")
    assert result.returncode == 0, result.stderr
    # The second entry can print 42 only if the first entry set n.
    assert result.stdout == "sandbox> sandbox> 42\nsandbox> "


def test_final_answer_after_output() -> None:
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
    result = _run_sandbox(user_input=f"{code}\nprint(42)\n")
    assert result.returncode == exit_code
    # Both cases exit before print(42) runs, so stdout has only the prompt.
    assert result.stdout.strip() == "sandbox>"
    # sandbox/cli.py:97: print(file=sys.stderr) writes one newline on Ctrl+C.
    # SystemExit(3) leaves stderr empty. Both cases should show no traceback.
    assert "Traceback" not in result.stderr


def test_protocol_failure_reports_partial_output() -> None:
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
