"""Run the installed sandbox command through worker startup and shutdown."""

import subprocess
import sys
from pathlib import Path

import pytest


def _run_sandbox(
    *args: str, user_input: str = "", worker_code: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Start the installed sandbox CLI in a subprocess.

    The CLI entry point calls sandbox.cli.main(), which parses args.
    """
    entry_point = Path(sys.executable).with_name("sandbox")
    command = [str(entry_point), *args]
    if worker_code is not None:
        # Run the same CLI entry point with a worker that exits on demand.
        bootstrap = (
            "import runpy, sys; from sandbox import process; "
            "process._COMMAND = [sys.executable, '-c', sys.argv.pop(1)]; "
            "sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        command = [sys.executable, "-c", bootstrap, worker_code, *command]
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
    result = _run_sandbox(str(path))
    assert result.returncode == 0, result.stderr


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
    worker_code = """
import os
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
print('{"v":1,"type":"stdout","exec_id":1,"text":"before"}', flush=True)
# Exit right after sending 'before', before sending a result message.
os._exit(7)
"""
    result = _run_sandbox(user_input="pass\n", worker_code=worker_code)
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
