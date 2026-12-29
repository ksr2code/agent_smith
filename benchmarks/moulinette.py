"""Locate the grader, run it under a clean env, parse validate output."""

import os
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
OVERALL_RE = re.compile(r"^\s*Overall:\s*(PASSED|FAILED)\s*$", re.MULTILINE)
CORRECTNESS_RE = re.compile(
    r"^\s*Correctness:\s*(PASSED|FAILED)\s*$", re.MULTILINE
)
METRICS_RE = re.compile(r"^\s*Metrics:\s*(VALID|INVALID)\s*$", re.MULTILINE)
LIMIT_ERROR_RE = re.compile(
    r"^\s*-\s+((?:Iterations|Input tokens|Output tokens|Time)"
    r"\s+\S+\s+exceeds limit\s+\S+)\s*$",
    re.MULTILINE,
)
NEXT_CORRECTNESS_RE = re.compile(r"^\s*Correctness:", re.MULTILINE)
DETAIL_MARKER = "Correctness check detail:"
INFRA_DETAIL_PREFIXES = ("Docker image", "Docker API error", "Execution error")
INFRA_VALIDATION_PREFIX = "Error validating solution:"
PASSED_FALSE_MAP = {"PASSED": True, "FAILED": False}
VALID_MAP = {"VALID": True, "INVALID": False}
LIST_INSTANCE_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*__[A-Za-z0-9][A-Za-z0-9._-]*-\d+$"
)
IMAGE_PRESENT_SNIPPET = """\
import sys
import docker
try:
    docker.from_env().images.get(sys.argv[1])
    print('present')
except docker.errors.ImageNotFound:
    print('absent')
"""

IMAGE_PULL_SNIPPET = """\
import sys
import docker
docker.from_env().images.pull(sys.argv[1], platform='linux/amd64')
"""

DUMP_TIMEOUT_S = 120.0
VALIDATE_TIMEOUT_S = 240.0
PING_TIMEOUT_S = 60.0
LIST_TIMEOUT_S = 900.0
PULL_TIMEOUT_S = 1800.0


@dataclass(frozen=True)
class GraderTimeouts:
    """A benchmark's grader subprocess timeouts, in seconds."""

    dump_s: float
    validate_s: float
    ping_s: float


GRADER_TIMEOUTS: dict[str, GraderTimeouts] = {
    "mbpp": GraderTimeouts(DUMP_TIMEOUT_S, VALIDATE_TIMEOUT_S, PING_TIMEOUT_S),
    "swebench": GraderTimeouts(900.0, 1200.0, PING_TIMEOUT_S),
}


def grader_timeouts(benchmark: str) -> GraderTimeouts:
    """The registered grader timeouts for a benchmark name."""
    return GRADER_TIMEOUTS[benchmark]


class GraderNotFound(ValueError):
    """No valid moulinette grader dir was found."""


class GraderError(RuntimeError):
    """A grader command failed outside the task pass/fail axis."""


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


CommandRunner = Callable[..., CommandResult]


@dataclass
class GraderVerdict:
    returncode: int
    overall: bool | None
    correctness: bool | None
    metrics_valid: bool | None
    errors: tuple[str, ...]
    infra_detail: str | None
    timed_out: bool
    output: str = ""


def repo_root() -> Path:
    """The root of this repository (the benchmarks package's parent)."""
    return Path(__file__).resolve().parent.parent


def moulinette_dir(explicit: Path | None = None) -> Path:
    """Resolve the grader dir: explicit, then $MOULINETTE_DIR, then sibling."""
    if explicit is not None:
        candidate = Path(explicit)
    elif os.environ.get("MOULINETTE_DIR"):
        candidate = Path(os.environ["MOULINETTE_DIR"])
    else:
        candidate = repo_root().parent / "moulinette"
    candidate = candidate.expanduser().resolve()
    valid = (candidate / "pyproject.toml").is_file() and (
        candidate / "moulinette" / "__main__.py"
    ).is_file()
    if not valid:
        raise GraderNotFound(
            f"no moulinette grader at {candidate}: it must contain "
            "pyproject.toml and moulinette/__main__.py; pass "
            "--moulinette-dir or set $MOULINETTE_DIR"
        )
    return candidate


def default_docker_host(runtime_dir: Path | None = None) -> str | None:
    """First Unix socket URL: rootless Docker, then rootless podman."""
    if runtime_dir is None:
        runtime_dir = Path(
            os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        )
    for candidate in (
        runtime_dir / "docker.sock",
        runtime_dir / "podman" / "podman.sock",
    ):
        if candidate.is_socket():
            return f"unix://{candidate}"
    return None


GRADER_SHIM_DIR = Path(__file__).resolve().parent / "grader_shim"


def grader_env(
    moulinette: Path,
    base: Mapping[str, str] | None = None,
    runtime_dir: Path | None = None,
) -> dict[str, str]:
    """An env from which uv/grader subprocesses cannot inherit our venv."""
    env = dict(base) if base is not None else dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env["UV_PROJECT_ENVIRONMENT"] = str(moulinette / ".venv")
    pythonpath = env.get("PYTHONPATH")
    if pythonpath:
        env["PYTHONPATH"] = f"{GRADER_SHIM_DIR}{os.pathsep}{pythonpath}"
    else:
        env["PYTHONPATH"] = str(GRADER_SHIM_DIR)
    if "DOCKER_HOST" not in env:
        docker_host = default_docker_host(runtime_dir)
        if docker_host is not None:
            env["DOCKER_HOST"] = docker_host
    return env


def _strip_output(text: str) -> str:
    return ANSI_RE.sub("", text).replace("\r\n", "\n")


def _last_flag(
    pattern: re.Pattern[str], table: dict[str, bool], text: str
) -> bool | None:
    matches = pattern.findall(text)
    if not matches:
        return None
    return table[matches[-1]]


def _detail_block(text: str) -> str | None:
    index = text.find(DETAIL_MARKER)
    if index == -1:
        return None
    block = text[index + len(DETAIL_MARKER) :]
    match = NEXT_CORRECTNESS_RE.search(block)
    if match is not None:
        block = block[: match.start()]
    block = block.strip()
    return block or None


def correctness_detail(text: str) -> str | None:
    """First line of the grader's `Correctness check detail:` block."""
    block = _detail_block(_strip_output(text))
    if block is None:
        return None
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    return lines[0] if lines else None


def parse_validate_output(text: str) -> dict[str, object]:
    """Parse validate output fail-closed: only a full PASSED line passes."""
    clean = _strip_output(text)
    return {
        "overall": _last_flag(OVERALL_RE, PASSED_FALSE_MAP, clean),
        "correctness": _last_flag(CORRECTNESS_RE, PASSED_FALSE_MAP, clean),
        "metrics_valid": _last_flag(METRICS_RE, VALID_MAP, clean),
        "errors": tuple(LIMIT_ERROR_RE.findall(clean)),
        "infra_detail": _infra_detail(clean),
    }


def _infra_detail(clean: str) -> str | None:
    block = _detail_block(clean)
    if block is not None:
        first_line = block.splitlines()[0].strip()
        if first_line.startswith(INFRA_DETAIL_PREFIXES):
            return block
    for line in clean.splitlines():
        if line.startswith(INFRA_VALIDATION_PREFIX):
            return line
    return None


def _as_text(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def run_command(
    cmd: list[str], *, cwd: Path, env: dict[str, str], timeout: float
) -> CommandResult:
    """Run a subprocess, mapping a timeout to returncode -1, timed_out."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            returncode=-1,
            stdout=_as_text(exc.stdout),
            stderr=_as_text(exc.stderr),
            timed_out=True,
        )
    return CommandResult(proc.returncode, proc.stdout, proc.stderr, False)


def _tail(result: CommandResult, limit: int = 300) -> str:
    text = (result.stdout + result.stderr).strip()
    return text[-limit:] if text else "(no output)"


class Grader:
    """Invoke the moulinette CLI from its own dir under a clean env."""

    def __init__(
        self, moulinette: Path, run: CommandRunner = run_command
    ) -> None:
        self.moulinette = moulinette
        self.run = run

    def dump(self, benchmark: str, task_id: int | str, output: Path) -> None:
        cmd = [
            "uv",
            "run",
            "moulinette_eval",
            "dump",
            benchmark,
            "--task-id",
            str(task_id),
            "--output",
            str(output.resolve()),
        ]
        result = self.run(
            cmd,
            cwd=self.moulinette,
            env=grader_env(self.moulinette),
            timeout=grader_timeouts(benchmark).dump_s,
        )
        if result.timed_out or result.returncode != 0 or not output.is_file():
            raise GraderError(
                f"dump task {task_id} failed (exit {result.returncode}): "
                f"{_tail(result)}"
            )

    def validate(
        self,
        benchmark: str,
        task_file: Path,
        solution_file: Path,
        *,
        skip_metrics: bool = False,
        log_to: Path | None = None,
    ) -> GraderVerdict:
        cmd = [
            "uv",
            "run",
            "moulinette_eval",
            "validate",
            benchmark,
            str(task_file.resolve()),
            str(solution_file.resolve()),
        ]
        if skip_metrics:
            cmd.append("--skip-metrics")
        try:
            result = self.run(
                cmd,
                cwd=self.moulinette,
                env=grader_env(self.moulinette),
                timeout=grader_timeouts(benchmark).validate_s,
            )
        except OSError as exc:
            if log_to is not None:
                log_to.parent.mkdir(parents=True, exist_ok=True)
                log_to.write_text(
                    "$ " + " ".join(cmd) + "\n" + f"{exc}\n",
                    encoding="utf-8",
                )
            return GraderVerdict(
                returncode=-1,
                overall=None,
                correctness=None,
                metrics_valid=None,
                errors=(),
                infra_detail=None,
                timed_out=False,
                output=str(exc),
            )
        if log_to is not None:
            _write_log(log_to, cmd, result)
        parsed = parse_validate_output(result.stdout + result.stderr)
        return GraderVerdict(
            returncode=result.returncode,
            overall=cast("bool | None", parsed["overall"]),
            correctness=cast("bool | None", parsed["correctness"]),
            metrics_valid=cast("bool | None", parsed["metrics_valid"]),
            errors=cast("tuple[str, ...]", parsed["errors"]),
            infra_detail=cast("str | None", parsed["infra_detail"]),
            timed_out=result.timed_out,
            output=result.stdout + result.stderr,
        )

    def ping(self, benchmark: str = "mbpp") -> None:
        cmd = [
            "uv",
            "run",
            "python",
            "-c",
            "import docker; docker.from_env().ping()",
        ]
        result = self.run(
            cmd,
            cwd=self.moulinette,
            env=grader_env(self.moulinette),
            timeout=grader_timeouts(benchmark).ping_s,
        )
        if result.timed_out or result.returncode != 0:
            raise GraderError(
                f"grader ping failed (exit {result.returncode}): "
                f"{_tail(result)}"
            )

    def list_swebench_instances(self, repo_pattern: str) -> list[str]:
        cmd = [
            "uv",
            "run",
            "moulinette_swebench",
            "list_instances",
            "--repo-pattern",
            repo_pattern,
            "--exclude-exam-pool",
            "True",
            "--sort-by-patch-length",
            "True",
            "--limit",
            "None",
        ]
        result = self.run(
            cmd,
            cwd=self.moulinette,
            env=grader_env(self.moulinette),
            timeout=LIST_TIMEOUT_S,
        )
        if result.timed_out or result.returncode != 0:
            raise GraderError(
                f"list_instances failed (exit {result.returncode}): "
                f"{_tail(result)}"
            )
        return [
            line.strip()
            for line in result.stdout.splitlines()
            if LIST_INSTANCE_ID_RE.match(line.strip())
        ]

    def image_present(self, benchmark: str, image: str) -> bool:
        cmd = ["uv", "run", "python", "-c", IMAGE_PRESENT_SNIPPET, image]
        result = self.run(
            cmd,
            cwd=self.moulinette,
            env=grader_env(self.moulinette),
            timeout=grader_timeouts(benchmark).ping_s,
        )
        if result.timed_out or result.returncode != 0:
            raise GraderError(
                f"image_present failed (exit {result.returncode}): "
                f"{_tail(result)}"
            )
        answer = result.stdout.strip()
        if answer == "present":
            return True
        if answer == "absent":
            return False
        raise GraderError(
            f"image_present failed (exit {result.returncode}): {_tail(result)}"
        )

    def pull_image(self, image: str) -> None:
        """Pull one image in the grader env, pinned to linux/amd64."""
        cmd = ["uv", "run", "python", "-c", IMAGE_PULL_SNIPPET, image]
        result = self.run(
            cmd,
            cwd=self.moulinette,
            env=grader_env(self.moulinette),
            timeout=PULL_TIMEOUT_S,
        )
        if result.timed_out or result.returncode != 0:
            raise GraderError(
                f"image pull failed (exit {result.returncode}): "
                f"{_tail(result)}"
            )


def _write_log(path: Path, cmd: list[str], result: CommandResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "$ " + " ".join(cmd) + "\n"
        f"exit {result.returncode} timed_out={result.timed_out}\n"
        "--- stdout ---\n"
        + result.stdout
        + "--- stderr ---\n"
        + result.stderr,
        encoding="utf-8",
    )
