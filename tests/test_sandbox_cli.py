"""Run the installed sandbox command through worker startup and shutdown."""

import subprocess
import sys
from pathlib import Path

import pytest


def _run_sandbox(
    *args: str, user_input: str = ""
) -> subprocess.CompletedProcess[str]:
    """Start the installed sandbox CLI in a subprocess.

    The CLI entry point calls sandbox.cli.main(), which parses args.
    """
    command = Path(sys.executable).with_name("sandbox")
    return subprocess.run(
        [str(command), *args],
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
