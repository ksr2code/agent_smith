"""T23 tests for identical SWE-bench tool output on the host and in Docker."""

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

import docker_env
import mcp_tools_swebench as tools
from mcp_tools_swebench import read_file
from models import SWEBenchTaskInput

# Opt in with T23_DOCKER_TESTS=1 and a cached linux/amd64 Debian image.
real = pytest.mark.skipif(
    os.getenv("T23_DOCKER_TESTS") != "1",
    reason="Set T23_DOCKER_TESTS=1 to run the real Docker comparison",
)


# A parameter named project tells pytest to run this fixture first.
# Pytest passes its return value (the project path) to that parameter.
@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test that requests project its own temporary project."""
    # Pytest restores these environment changes when the test ends.
    # Clear the container ID so tools read files on the host.
    # raising=False allows the variable to be missing already.
    monkeypatch.delenv("AGENT_CONTAINER", raising=False)
    # Use pytest's temporary directory as the local project root.
    monkeypatch.setenv("TESTBED_PATH", str(tmp_path))
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def container(project: Path) -> Iterator[docker_env.Container]:
    """Copy the project supplied by pytest into the test container."""
    task = SWEBenchTaskInput(
        instance_id="fixture",
        problem_statement="",
        docker_image="debian:bookworm-slim",
        eval_script="",
    )
    box = docker_env.start_instance_container(task, uuid4().hex)
    try:
        box.copy_in(project / "pkg", "/testbed/pkg")
        yield box
    finally:
        box.remove()


# Pytest runs the project fixture before this test and passes in its path.
def test_read_file_returns_numbered_lines_from_original_host_file(
    project: Path,
) -> None:
    """With AGENT_CONTAINER unset, read the local file with line numbers."""
    assert read_file("pkg/core.py") == "1: def add(a, b):\n2:     return a + b"


@real
def test_read_file_from_container_copy_matches_original_host_snapshot(
    project: Path,
    container: docker_env.Container,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that read_file reads the container copy and matches local output."""
    # Pytest gives this test and the container fixture the same project path.
    # A and C are paths. B is the saved, line-numbered text from A.
    original_host_file = project / "pkg" / "core.py"
    original_host_snapshot = read_file("pkg/core.py")
    container_copy = "/testbed/pkg/core.py"

    # Check that C starts with the same contents as A.
    assert container.exec(["cat", container_copy]) == (
        original_host_file.read_text(encoding="utf-8").strip()
    )
    # Change A. The saved text (B) and container copy (C) stay the same.
    original_host_file.write_text("changed on the host\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_CONTAINER", container.id)
    monkeypatch.setenv("TESTBED_PATH", "/testbed")
    container_copy_output = read_file("pkg/core.py")
    assert container_copy_output == original_host_snapshot


def test_container_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check three path scenarios with mocked Docker commands.

    1. Check that /testbed is a directory in box-a.
    2. Normalize project paths, make them relative, and reject escapes.
    3. Check /missing in box-b and raise ToolError for the missing root.
    """
    # 1. Check /testbed inside box-a.
    # Simulate exit code 0 with empty stdout and stderr.
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
    # Record the subprocess calls without starting Docker.
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("AGENT_CONTAINER", "box-a")
    monkeypatch.setenv("TESTBED_PATH", "/testbed")
    # Read the settings above and check the project directory.
    backend = tools.get_backend()
    # Verify that Docker receives exactly one directory check.
    run.assert_called_once_with(
        ["docker", "exec", "box-a", "test", "-d", "/testbed"],
        # Return exit code 1 without raising CalledProcessError.
        # Failure path for test -d (see box-b below):
        # test -d /missing -> exit 1, empty stderr (no directory at that path).
        # subprocess.run(check=False) -> result with returncode=1 -> _exec().
        # _exec() -> passes result to _test() -> returns False.
        # is_dir() -> passes False to DockerBackend.__init__().
        # __init__() -> raises ToolError:
        # "TESTBED_PATH is not an existing directory: /missing"
        # get_backend() -> propagates ToolError -> pytest.raises() catches it.
        check=False,
        capture_output=True,  # Collect stdout and stderr.
        timeout=30,  # Limit the wait to 30 seconds.
    )

    # 2. Normalize project paths and reject paths outside /testbed.
    # Enter pkg and go back one level to reach core.py.
    assert backend.confine("./pkg/../core.py") == "/testbed/core.py"
    # Drop the project root to get a project-relative path.
    assert backend.relative_of("/testbed/pkg/core.py") == "pkg/core.py"
    # Require an escape error for each path outside the project.
    for path in ("../outside", "/testbed-other/file", "/etc/passwd"):
        with pytest.raises(tools.ToolError, match="escapes"):
            backend.confine(path)

    # 3. Switch to box-b and check its configured project directory.
    monkeypatch.setenv("AGENT_CONTAINER", "box-b")
    monkeypatch.setenv("TESTBED_PATH", "/missing")
    # Exit code 1 means the new path failed the directory check.
    run.return_value.returncode = 1
    with pytest.raises(tools.ToolError, match="not an existing directory"):
        tools.get_backend()
    # Read the last command and skip the leading docker and exec.
    assert run.call_args.args[0][2:] == ["box-b", "test", "-d", "/missing"]
