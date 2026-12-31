"""Grader access: dir resolution, env hygiene, validate parsing, commands."""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from benchmarks import moulinette
from benchmarks.moulinette import (
    DUMP_TIMEOUT_S,
    CommandResult,
    Grader,
    GraderError,
    GraderNotFound,
    default_docker_host,
    grader_env,
    moulinette_dir,
    parse_validate_output,
)

PASSED_OUTPUT = """\
============================================================
VALIDATING SOLUTION
============================================================
Task ID: 11
Benchmark: mbpp
Success claimed: True
============================================================
STEP 1: CORRECTNESS VALIDATION
============================================================
Correctness: PASSED
============================================================
STEP 2: METRICS VALIDATION
============================================================
Iterations: 1 / 10 OK
Input tokens: 120 / 6000 OK
Output tokens: 15 / 1500 OK
Time: 4.2s / 120.0s OK
Metrics: VALID
============================================================
FINAL RESULT
============================================================
Correctness: PASSED
Metrics: VALID
Overall: PASSED
"""

FAILED_OUTPUT = """\
============================================================
VALIDATING SOLUTION
============================================================
Task ID: 11
Benchmark: mbpp
Success claimed: False
============================================================
STEP 1: CORRECTNESS VALIDATION
============================================================
Correctness check detail: Traceback (most recent call last):
  File "<string>", line 2, in <module>
NameError: name 'remove_Occ' is not defined
Correctness: FAILED
============================================================
STEP 2: METRICS VALIDATION
============================================================
Iterations: 1 / 10 OK
Input tokens: 120 / 6000 OK
Output tokens: 15 / 1500 OK
Time: 4.2s / 120.0s OK
Metrics: VALID
============================================================
FINAL RESULT
============================================================
Correctness: FAILED
Metrics: VALID
Overall: FAILED
"""

LIMIT_ERRORS_OUTPUT = """\
STEP 2: METRICS VALIDATION
============================================================
Iterations: 11 / 10 EXCEEDED
  - Iterations 11 exceeds limit 10
Input tokens: 7000 / 6000 EXCEEDED
  - Input tokens 7000 exceeds limit 6000
Output tokens: 1600 / 1500 EXCEEDED
  - Output tokens 1600 exceeds limit 1500
Time: 130.0s / 120.0s EXCEEDED
  - Time 130.0s exceeds limit 120.0s
Metrics: INVALID
============================================================
FINAL RESULT
============================================================
Overall: FAILED
"""


def _make_grader(root: Path) -> Path:
    """A minimal grader dir: pyproject.toml + moulinette/__main__.py."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "moulinette").mkdir(exist_ok=True)
    (root / "pyproject.toml").touch()
    (root / "moulinette" / "__main__.py").touch()
    return root


class FakeRunner:
    """Canned CommandRunner that records every call."""

    def __init__(
        self, result: CommandResult, create_output: bool = False
    ) -> None:
        self.result = result
        self.create_output = create_output
        self.calls: list[tuple[list[str], Path, dict[str, str], float]] = []

    def __call__(
        self, cmd: list[str], *, cwd: Path, env: dict[str, str], timeout: float
    ) -> CommandResult:
        self.calls.append((cmd, cwd, env, timeout))
        if self.create_output:
            output = Path(cmd[cmd.index("--output") + 1])
            output.write_text("{}", encoding="utf-8")
        return self.result


def test_dir_resolution_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    explicit = _make_grader(tmp_path / "a")
    via_env = _make_grader(tmp_path / "envdir")
    _make_grader(tmp_path / "moulinette")
    monkeypatch.setattr(moulinette, "repo_root", lambda: fake_repo)
    monkeypatch.setenv("MOULINETTE_DIR", str(via_env))
    assert moulinette_dir(explicit) == explicit.resolve()
    assert moulinette_dir(None) == via_env.resolve()
    monkeypatch.delenv("MOULINETTE_DIR")
    assert moulinette_dir(None) == (tmp_path / "moulinette").resolve()


def test_dir_is_resolved_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_grader(tmp_path / "g")
    monkeypatch.chdir(tmp_path)
    result = moulinette_dir(Path("g"))
    assert result.is_absolute()
    assert result == (tmp_path / "g").resolve()


def test_missing_dir_names_the_fix(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(GraderNotFound) as excinfo:
        moulinette_dir(empty)
    message = str(excinfo.value)
    assert "MOULINETTE_DIR" in message
    assert "--moulinette-dir" in message
    assert str(empty.resolve()) in message


def test_grader_env_hygiene(tmp_path: Path) -> None:
    grader = _make_grader(tmp_path / "grader")
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir()
    base = {
        "PATH": "x",
        "VIRTUAL_ENV": "/elsewhere/.venv",
        "UV_PROJECT_ENVIRONMENT": "/student/.venv",
    }
    env = grader_env(grader, base=base, runtime_dir=runtime_dir)
    assert "VIRTUAL_ENV" not in env
    assert env["UV_PROJECT_ENVIRONMENT"] == f"{grader}/.venv"
    assert env["PATH"] == "x"
    assert "DOCKER_HOST" not in env

    socket = runtime_dir / "podman" / "podman.sock"
    socket.parent.mkdir()
    _make_socket(socket)
    env = grader_env(grader, base=base, runtime_dir=runtime_dir)
    assert env["DOCKER_HOST"] == f"unix://{runtime_dir}/podman/podman.sock"

    with_docker = {**base, "DOCKER_HOST": "tcp://kept:2375"}
    env = grader_env(grader, base=with_docker, runtime_dir=runtime_dir)
    assert env["DOCKER_HOST"] == "tcp://kept:2375"


def test_grader_env_prepends_the_shim_dir_to_pythonpath(
    tmp_path: Path,
) -> None:
    grader = _make_grader(tmp_path / "grader")
    env = grader_env(grader, base={"PATH": "x"})
    assert env["PYTHONPATH"] == str(moulinette.GRADER_SHIM_DIR)


def test_grader_env_keeps_an_existing_pythonpath_after_the_shim(
    tmp_path: Path,
) -> None:
    grader = _make_grader(tmp_path / "grader")
    base = {"PATH": "x", "PYTHONPATH": "/existing"}
    env = grader_env(grader, base=base)
    assert env["PYTHONPATH"] == os.pathsep.join(
        [str(moulinette.GRADER_SHIM_DIR), "/existing"]
    )


STUB_WITHOUT_DEL = """\
class ResourceTracker:
    def register(self) -> int:
        return 1
"""

STUB_WITH_DEL = """\
class ResourceTracker:
    def __del__(self) -> None:
        pass
"""

PROBE_CALL_DEL = """\
import multiprocess.resource_tracker as rt
rt.ResourceTracker().__del__()
print("call-ok")
"""

PROBE_DEL_QUALNAME = """\
import multiprocess.resource_tracker as rt
print(rt.ResourceTracker.__del__.__qualname__)
"""


def _run_python_with_shim(
    tmp_path: Path, stub_body: str | None, probe: str
) -> subprocess.CompletedProcess[str]:
    pythonpath = str(moulinette.GRADER_SHIM_DIR)
    if stub_body is not None:
        stub_root = tmp_path / "stubhome"
        package = stub_root / "multiprocess"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "resource_tracker.py").write_text(
            stub_body, encoding="utf-8"
        )
        pythonpath += os.pathsep + str(stub_root)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": pythonpath,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        env=env,
        text=True,
        timeout=60,
        check=False,
    )


def test_shim_adds_a_noop_del_when_the_tracker_lacks_one(
    tmp_path: Path,
) -> None:
    proc = _run_python_with_shim(tmp_path, STUB_WITHOUT_DEL, PROBE_CALL_DEL)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "call-ok"


def test_shim_leaves_an_existing_del_untouched(tmp_path: Path) -> None:
    proc = _run_python_with_shim(tmp_path, STUB_WITH_DEL, PROBE_DEL_QUALNAME)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ResourceTracker.__del__"


def test_shim_stays_quiet_when_the_import_fails(tmp_path: Path) -> None:
    proc = _run_python_with_shim(
        tmp_path,
        'raise ImportError("resource_tracker unavailable in this test")',
        'print("started")',
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "started"
    assert "sitecustomize" not in proc.stderr


def test_docker_socket_is_preferred_over_podman(tmp_path: Path) -> None:
    grader = _make_grader(tmp_path / "grader")
    runtime_dir = tmp_path / "run"
    podman = runtime_dir / "podman"
    podman.mkdir(parents=True)
    _make_socket(podman / "podman.sock")
    _make_socket(runtime_dir / "docker.sock")
    assert (
        default_docker_host(runtime_dir) == f"unix://{runtime_dir}/docker.sock"
    )
    base = {"PATH": "x"}
    env = grader_env(grader, base=base, runtime_dir=runtime_dir)
    assert env["DOCKER_HOST"] == f"unix://{runtime_dir}/docker.sock"


@pytest.mark.parametrize(
    ("text", "overall", "correctness"),
    [(PASSED_OUTPUT, True, True), (FAILED_OUTPUT, False, False)],
)
def test_parse_validate_pass_and_fail(
    text: str, overall: bool, correctness: bool
) -> None:
    parsed = parse_validate_output(text)
    assert parsed["overall"] is overall
    assert parsed["correctness"] is correctness
    assert parsed["metrics_valid"] is True
    assert parsed["errors"] == ()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Correctness: FAILED\nMetrics: VALID\n", None),
        ("The line Overall: PASSED is expected\n", None),
        ("Overall: \x1b[32mPASSED\x1b[0m\n", True),
        ("Overall: \x1b[32mPASSED\x1b[0m\r\n", True),
    ],
)
def test_parse_validate_fail_closed(text: str, expected: bool | None) -> None:
    assert parse_validate_output(text)["overall"] is expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("Overall: FAILED", "Overall: PASSED", True),
        ("Overall: PASSED", "Overall: FAILED", False),
    ],
)
def test_parse_validate_uses_the_last_overall_line(
    first: str, second: str, expected: bool
) -> None:
    text = f"{first}\nsome interim grader output\n{second}\n"
    assert parse_validate_output(text)["overall"] is expected


def test_parse_validate_collects_limit_errors() -> None:
    parsed = parse_validate_output(LIMIT_ERRORS_OUTPUT)
    assert parsed["errors"] == (
        "Iterations 11 exceeds limit 10",
        "Input tokens 7000 exceeds limit 6000",
        "Output tokens 1600 exceeds limit 1500",
        "Time 130.0s exceeds limit 120.0s",
    )


@pytest.mark.parametrize(
    ("detail", "found"),
    [
        (
            (
                "Docker image 'python:3.11-slim' not found. Run: "
                "docker pull python:3.11-slim"
            ),
            True,
        ),
        ("Docker API error: 500 Server Error for url", True),
        ("Traceback (most recent call last):\nAssertionError", False),
        ("Execution timed out after 30 seconds", False),
    ],
)
def test_parse_validate_flags_grader_infrastructure(
    detail: str, found: bool
) -> None:
    text = (
        "STEP 1: CORRECTNESS VALIDATION\n"
        f"Correctness check detail: {detail}\n"
        "Correctness: FAILED\n"
        "Overall: FAILED\n"
    )
    parsed = parse_validate_output(text)
    assert (parsed["infra_detail"] is not None) is found


def test_grader_validate_writes_the_log_when_the_grader_never_runs(
    tmp_path: Path,
) -> None:
    grader_dir = _make_grader(tmp_path / "grader")

    def refuse(cmd: list[str], **kwargs: object) -> CommandResult:
        raise OSError("no uv on PATH")

    grader = Grader(grader_dir, run=refuse)
    task_file = tmp_path / "task.json"
    task_file.write_text("{}", encoding="utf-8")
    solution_file = tmp_path / "solution.json"
    solution_file.write_text("{}", encoding="utf-8")
    log_to = tmp_path / "logs" / "validate.txt"
    verdict = grader.validate("mbpp", task_file, solution_file, log_to=log_to)
    assert verdict.overall is None
    assert verdict.returncode == -1
    text = log_to.read_text(encoding="utf-8")
    assert "moulinette_eval" in text
    assert "no uv on PATH" in text


def test_grader_dump_command_shape(tmp_path: Path) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    runner = FakeRunner(
        CommandResult(returncode=0, stdout="", stderr="", timed_out=False),
        create_output=True,
    )
    output = tmp_path / "artifacts" / "task.json"
    output.parent.mkdir()
    Grader(grader_dir, run=runner).dump("mbpp", 11, output)
    assert len(runner.calls) == 1
    cmd, cwd, env, timeout = runner.calls[0]
    assert cmd == [
        "uv",
        "run",
        "moulinette_eval",
        "dump",
        "mbpp",
        "--task-id",
        "11",
        "--output",
        str(output.resolve()),
    ]
    assert cwd == grader_dir
    assert env == grader_env(grader_dir)
    assert timeout == DUMP_TIMEOUT_S

    failing = FakeRunner(
        CommandResult(returncode=1, stdout="", stderr="nope", timed_out=False),
        create_output=True,
    )
    with pytest.raises(GraderError, match="exit 1"):
        Grader(grader_dir, run=failing).dump("mbpp", 11, output)


def test_grader_validate_never_raises_on_task_failure(tmp_path: Path) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    runner = FakeRunner(
        CommandResult(
            returncode=1, stdout=FAILED_OUTPUT, stderr="", timed_out=False
        )
    )
    grader = Grader(grader_dir, run=runner)
    task_file = tmp_path / "task.json"
    task_file.write_text("{}", encoding="utf-8")
    solution_file = tmp_path / "solution.json"
    solution_file.write_text("{}", encoding="utf-8")
    log_to = tmp_path / "logs" / "validate.txt"
    verdict = grader.validate(
        "mbpp", task_file, solution_file, skip_metrics=True, log_to=log_to
    )
    assert verdict.returncode == 1
    assert verdict.overall is False
    cmd, _cwd, _env, _timeout = runner.calls[0]
    assert cmd == [
        "uv",
        "run",
        "moulinette_eval",
        "validate",
        "mbpp",
        str(task_file.resolve()),
        str(solution_file.resolve()),
        "--skip-metrics",
    ]
    assert FAILED_OUTPUT in log_to.read_text(encoding="utf-8")

    plain = FakeRunner(
        CommandResult(
            returncode=1, stdout=FAILED_OUTPUT, stderr="", timed_out=False
        )
    )
    Grader(grader_dir, run=plain).validate("mbpp", task_file, solution_file)
    assert plain.calls[0][0] == [
        "uv",
        "run",
        "moulinette_eval",
        "validate",
        "mbpp",
        str(task_file.resolve()),
        str(solution_file.resolve()),
    ]


_SOCKET_TEMP_DIRS: list[Path] = []


@pytest.fixture(scope="module", autouse=True)
def _remove_socket_temp_dirs() -> Iterator[None]:
    """Remove the private socket directories when the module ends."""
    yield
    for directory in _SOCKET_TEMP_DIRS:
        shutil.rmtree(directory, ignore_errors=True)


def _make_socket(path: Path) -> None:
    """Create a Unix socket file at path that outlives the bind."""
    real = Path(tempfile.mkdtemp(prefix="sock-"))
    _SOCKET_TEMP_DIRS.append(real)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(real / path.name))
    sock.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(real / path.name)


def test_a_regular_file_named_docker_sock_does_not_shadow_podman(
    tmp_path: Path,
) -> None:
    grader = _make_grader(tmp_path / "grader")
    runtime_dir = tmp_path / "run"
    (runtime_dir / "podman").mkdir(parents=True)
    _make_socket(runtime_dir / "podman" / "podman.sock")
    (runtime_dir / "docker.sock").touch()
    assert (
        default_docker_host(runtime_dir)
        == f"unix://{runtime_dir}/podman/podman.sock"
    )
    base = {"PATH": "x"}
    env = grader_env(grader, base=base, runtime_dir=runtime_dir)
    assert env["DOCKER_HOST"] == f"unix://{runtime_dir}/podman/podman.sock"


def test_regular_files_are_not_sockets(tmp_path: Path) -> None:
    grader = _make_grader(tmp_path / "grader")
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir()
    (runtime_dir / "docker.sock").touch()
    podman = runtime_dir / "podman"
    podman.mkdir()
    (podman / "podman.sock").touch()
    assert default_docker_host(runtime_dir) is None
    base = {"PATH": "x"}
    env = grader_env(grader, base=base, runtime_dir=runtime_dir)
    assert "DOCKER_HOST" not in env
