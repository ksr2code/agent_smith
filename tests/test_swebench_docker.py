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

# Opt in with T23_DOCKER_TESTS=1 and a cached linux/amd64 Python image.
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
        docker_image="python:3.10-bookworm",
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
    """Compare the container copy with the original host output."""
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

    with pytest.raises(tools.ToolError) as missing:
        read_file("missing.py")
    assert str(missing.value) == (
        "cannot read /testbed/missing.py: [Errno 2] "
        "No such file or directory: '/testbed/missing.py'"
    )
    with pytest.raises(tools.ToolError, match="not a regular file"):
        read_file("pkg")


def test_missing_file_matches_local_error(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare the full read_file error at the same project path."""
    with pytest.raises(tools.ToolError) as local:
        read_file("missing.py")
    monkeypatch.setenv("AGENT_CONTAINER", "box-a")
    monkeypatch.setattr(tools.DockerBackend, "is_dir", Mock(return_value=True))
    monkeypatch.setattr(tools.DockerBackend, "_test", Mock(return_value=False))
    with pytest.raises(tools.ToolError) as docker:
        read_file("missing.py")
    assert str(docker.value) == str(local.value)


def test_container_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check three path scenarios with mocked Docker commands.

    1. Check that /testbed is a directory in box-a.
    2. Normalize project paths, make them relative, and reject escapes.
    3. Check /missing in box-b and raise ToolError for the missing root.
    """
    monkeypatch.setattr(
        tools.DockerBackend, "base_commit", Mock(return_value=None)
    )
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


def test_container_command_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check three command scenarios with a mock that records each call.

    1. run() passes the container, working directory, and literal arguments.
       It sends stdin separately and returns the mock's exit code.
    2. run_shell() passes the full pipeline as one argument to sh -c.
    3. An empty command or an out-of-project directory raises ToolError
       before the mock is called.
    """
    monkeypatch.setattr(
        tools.DockerBackend, "base_commit", Mock(return_value=None)
    )
    monkeypatch.setattr(tools.DockerBackend, "is_dir", Mock(return_value=True))
    backend = tools.DockerBackend("box-a", "/testbed")
    capture = Mock(return_value=tools.CommandResult(7, "", "error", 0, False))
    monkeypatch.setattr(tools, "_spawn_and_capture", capture)

    # 1. Valid run(): pass the command arguments and stdin to the mock.
    result = backend.run(["echo", "two words", "$HOME"], "pkg", "a'b", 5)
    command = capture.call_args.args[0]
    assert command[:6] == [
        "docker",
        "exec",
        "-i",
        "-w",
        "/testbed/pkg",
        "box-a",
    ]
    # Full command list with indices:
    #   0 "docker", 1 "exec", 2 "-i", 3 "-w", 4 "/testbed/pkg", 5 "box-a"
    #   6 "timeout", 7 "-s", 8 "KILL", 9 "--", 10 "5"
    #   11 "echo" (-3), 12 "two words" (-2), 13 "$HOME" (-1)
    # There are 14 items, so [-3:] starts at 14 - 3 = 11 and takes 11 to 13.
    assert command[-3:] == ["echo", "two words", "$HOME"]
    assert capture.call_args.kwargs["stdin"] == "a'b"
    assert result.exit_code == 7

    # 2. Valid run_shell(): pass the whole pipeline to sh -c.
    backend.run_shell("echo a | cat", ".", 5)
    command = capture.call_args.args[0]
    assert command[:5] == ["docker", "exec", "-w", "/testbed", "box-a"]
    # Full command list with indices:
    #   0 "docker", 1 "exec", 2 "-w", 3 "/testbed", 4 "box-a"
    #   5 "timeout", 6 "-s", 7 "KILL", 8 "--", 9 "5"
    #   10 "sh" (-3), 11 "-c" (-2), 12 "echo a | cat" (-1)
    # There are 13 items, so [-3:] starts at 13 - 3 = 10 and takes 10 to 12.
    assert command[-3:] == ["sh", "-c", "echo a | cat"]

    # 3. Validation fails for an empty command or a path outside the project.
    capture.reset_mock()
    with pytest.raises(tools.ToolError, match="empty"):
        backend.run([], ".", None, 5)
    with pytest.raises(tools.ToolError, match="escapes"):
        backend.run_shell("pwd", "../outside", 5)
    # The mock recorded zero calls, so both errors were caught before launch.
    capture.assert_not_called()


@real
def test_container_command_output(
    container: docker_env.Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run real commands on the host and in Docker.

    1. Compare stdout, stderr, and exit status for the same shell command.
    2. In Docker, check the working directory, unchanged stdin and
       arguments, exit code 137, and rejection of invalid UTF-8 in strict mode.
    """
    # 1. Run the same command on the host and in Docker, then compare results.
    command = "printf hello | cat; printf problem >&2; exit 7"
    host_output = tools.run_command(command, "pkg")
    monkeypatch.setenv("AGENT_CONTAINER", container.id)
    monkeypatch.setenv("TESTBED_PATH", "/testbed")
    assert tools.run_command(command, "pkg") == host_output

    # 2. Get the backend for the same container to test each result directly.
    backend = tools.get_backend()
    # pwd shows the working directory inside the container.
    assert backend.run(["pwd"], "pkg", None, 5).stdout == "/testbed/pkg\n"
    # cat should print exactly what it reads from stdin.
    text = "a'b $HOME\r\n你好\n"
    assert backend.run(["cat"], ".", text, 5).stdout == text
    # printf should print $HOME literally when passed as a normal argument.
    assert (
        backend.run(["printf", "%s", "$HOME x"], ".", None, 5).stdout
        == "$HOME x"
    )
    # A command that exits on its own should keep its exit code.
    assert backend.run_shell("exit 137", ".", 5).exit_code == 137
    # Strict decoding should reject the invalid UTF-8 byte.
    with pytest.raises(tools.ToolError, match="not valid UTF-8"):
        backend.run(["printf", r"\377"], ".", None, 5, strict=True)


@real
def test_container_command_timeout(container: docker_env.Container) -> None:
    """Check that a timeout stops a real command and keeps its output.

    1. Give the command 0.5 seconds to print, sleep, and create a file.
    2. Expect CommandTimeout with the output it printed before stopping.
    3. Check that the file is still absent after the planned write time.
    """
    backend = tools.DockerBackend(container.id, "/testbed")
    # 1. Test run_shell() with a command that lasts longer than 0.5 s.
    #    Print "started" to stdout and an invalid UTF-8 byte to stderr.
    #    Then sleep for 2 s before creating the file named late.
    with pytest.raises(tools.CommandTimeout) as caught:
        backend.run_shell(
            r"printf started; printf '\377' >&2; sleep 2; touch late",
            ".",
            0.5,
            strict=True,
        )

    # 2. Check that the timeout still carries the output printed so far.
    assert caught.value.stdout == "started"  # Text printed before sleep.
    assert caught.value.stderr == "\ufffd"  # U+FFFD replaces the invalid byte.

    # 3. Use container.exec() for a separate check in the same container.
    #    Wait 2 s, then check that the timed-out command never created late.
    container.exec(["sh", "-c", "sleep 2; test ! -e /testbed/late"])


@real
def test_container_file_tools(
    project: Path,
    container: docker_env.Container,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare file edits, listings and searches on the host and in Docker.

    1. Run the same edit and searches on both copies.
    2. Compare results after accounting for the different project roots.
    3. Check that later Docker writes leave the host copy alone.
    """

    def exercise() -> list[str]:
        return [
            tools.edit_file("pkg/core.py", "a + b", "a - b"),
            tools.read_file("pkg/core.py"),
            tools.list_files("pkg"),
            tools.search_code("add"),
            tools.search_function_or_class_definition_in_code("add"),
            tools.find_references("add", "pkg/core.py", 1),
        ]

    # Include a real reference, an ignored build file and a hidden Git file.
    package = project / "pkg"
    for name in ("usage.py", "build/generated.py", ".git/hidden.py"):
        path = package / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("answer = add(1, 2)\n", encoding="utf-8")
    container.copy_in(package, "/testbed")
    # 1. Save all six host results before switching to Docker.
    host = exercise()
    assert "usage.py" in host[-1]
    monkeypatch.setenv("AGENT_CONTAINER", container.id)
    monkeypatch.setenv("TESTBED_PATH", "/testbed")
    # 2. Search results print absolute paths, so match their root prefixes.
    expected = [result.replace(str(project), "/testbed") for result in host]
    assert exercise() == expected

    # 3. Change only the container file and check both copies.
    backend = tools.get_backend()
    text = "a'b $HOME 你好\r\n"
    backend.write_text("pkg/core.py", text)
    assert backend.read_text("pkg/core.py") == text
    assert "a - b" in (package / "core.py").read_text(encoding="utf-8")
    with pytest.raises(tools.ToolError, match="escapes"):
        backend.write_text("../outside", text)
    with pytest.raises(tools.ToolError, match="regular file"):
        backend.write_text("pkg", text)


def test_one_docker_call_reads_all_python_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read two source files in one call and report a failed scan."""
    monkeypatch.setattr(
        tools.DockerBackend, "base_commit", Mock(return_value=None)
    )
    monkeypatch.setattr(tools.DockerBackend, "is_dir", Mock(return_value=True))
    backend = tools.DockerBackend("box-a", "/testbed")
    records = '["/testbed/a.py", "a = 1"]\n["/testbed/b.py", "b = 2"]\n'
    scan = Mock(return_value=tools.CommandResult(0, records, "", 0, False))
    monkeypatch.setattr(tools, "_spawn_and_capture", scan)
    assert list(backend.iter_python_files()) == [
        ("/testbed/a.py", "a = 1"),
        ("/testbed/b.py", "b = 2"),
    ]
    scan.assert_called_once()
    command = scan.call_args.args[0]
    assert command[5:11] == ["timeout", "-s", "KILL", "--", "30", "python3"]
    assert tools._SCAN_FILES in command

    # A failed scan must not look like a project with no Python files.
    scan.return_value = tools.CommandResult(1, "", "scan failed", 0, False)
    with pytest.raises(tools.ToolError, match="scan failed"):
        list(backend.iter_python_files())


def test_incomplete_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject partial records before returning any search or list results."""
    monkeypatch.setattr(tools.DockerBackend, "is_dir", Mock(return_value=True))
    backend = tools.DockerBackend("box-a", "/testbed")
    capture = Mock()
    monkeypatch.setattr(tools, "_spawn_and_capture", capture)
    for dropped, abandoned in [(1, False), (0, True)]:
        capture.return_value = tools.CommandResult(
            0, '["a.py", "partial', "", dropped, abandoned
        )
        with pytest.raises(tools.ToolError, match="incomplete"):
            next(backend.iter_python_files())
    capture.side_effect = tools.CommandTimeout("", "", 0, False)
    with pytest.raises(tools.ToolError, match="scan timed out"):
        backend.list_files(".")


@real
def test_scan_output_limit(
    container: docker_env.Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the scan cap is enforced by the real pipe reader."""
    backend = tools.DockerBackend(container.id, "/testbed")
    monkeypatch.setattr(tools, "SCAN_CAP_BYTES", 8)
    with pytest.raises(tools.ToolError, match="incomplete"):
        backend.list_files(".")


@real
def test_scan_timeout(
    container: docker_env.Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out scanner must stop before it can create a late file."""
    backend = tools.DockerBackend(container.id, "/testbed")
    monkeypatch.setattr(tools, "SCAN_TIMEOUT_S", 0.5)
    monkeypatch.setattr(
        tools, "_SCAN_FILES", "import time; time.sleep(2); open('late', 'w')"
    )
    with pytest.raises(tools.ToolError, match="scan timed out"):
        list(backend.iter_python_files())
    container.exec(["sh", "-c", "sleep 2; test ! -e /testbed/late"])


@real
def test_container_eval_and_patch(
    project: Path,
    container: docker_env.Container,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the same evaluation and Git patch on the host and in Docker.

    1. Pin the starting commit before editing a tracked file.
    2. Run the evaluation script against the edit.
    3. Include both a later commit and an untracked file in the patch.
    """
    script = project.parent / (project.name + "-eval.sh")
    script.write_text("grep 'return a - b' pkg/core.py\n", encoding="utf-8")
    container.copy_in(script, "/eval.sh")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))

    def exercise() -> tuple[str, str]:
        backend = tools.get_backend()

        def git(*args: str) -> None:
            argv = [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.org",
            ]
            result = backend.run([*argv, *args], ".", None, 10)
            assert result.exit_code == 0, result.stderr

        git("init", "-q")
        git("add", "pkg")
        git("commit", "-qm", "base")
        assert tools.get_patch() == "No changes detected"
        tools.edit_file("pkg/core.py", "a + b", "a - b")
        report = tools.run_tests()
        assert "Exit code: 0" in report and "return a - b" in report
        git("commit", "-qam", "edit")
        backend.write_text(backend.confine("new file.py"), "value = 1\n")
        patch = tools.get_patch()
        assert "+    return a - b" in patch and "+value = 1" in patch
        return report, patch

    host = exercise()
    monkeypatch.setenv("AGENT_CONTAINER", container.id)
    monkeypatch.setenv("TESTBED_PATH", "/testbed")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", "/eval.sh")
    assert exercise() == host


def test_container_base_commit_isolated_by_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep distinct starting commits for two containers using /testbed."""
    monkeypatch.setattr(tools, "_DOCKER_BASES", {})
    monkeypatch.setattr(tools.DockerBackend, "is_dir", Mock(return_value=True))
    monkeypatch.setattr(
        tools.DockerBackend, "is_repo_top_level", Mock(return_value=True)
    )
    run = Mock(
        side_effect=[
            tools.CommandResult(0, head, "", 0, False)
            for head in ("first", "second")
        ]
    )
    monkeypatch.setattr(tools.DockerBackend, "run", run)
    first = tools.DockerBackend("box-a", "/testbed")
    second = tools.DockerBackend("box-b", "/testbed")
    assert first.base_commit() == "first"
    assert second.base_commit() == "second"
    assert run.call_count == 2


@real
def test_container_patch_requires_project_root(
    container: docker_env.Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a nested project and include new files in an empty repository."""
    monkeypatch.setenv("AGENT_CONTAINER", container.id)
    container.exec(["git", "init", "-q", "/testbed"])

    # Git can find the parent repository from pkg. Reject that parent.
    monkeypatch.setenv("TESTBED_PATH", "/testbed/pkg")
    with pytest.raises(tools.ToolError, match="repository root"):
        tools.get_patch()

    # With no initial commit, compare the project against the empty tree.
    monkeypatch.setenv("TESTBED_PATH", "/testbed")
    tools.run_command("mkdir build && touch build/generated.py")
    patch = tools.get_patch()
    assert "+def add(a, b):" in patch
    assert "generated.py" not in patch
