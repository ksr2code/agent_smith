"""SWE-bench MCP tools (T10): the FastMCP server "swebench-tools".
Thin tools over the Backend Protocol I/O seam (ADR-0009); stdio by
default, "http" serves streamable HTTP.
T23 L811-824 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import ast
import builtins
import errno
import fnmatch
import io
import json
import os
import posixpath
import re
import signal
import stat as stat_module
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Protocol, cast

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

try:  # the regex parser the re package itself uses
    import re._parser as _sre_parser  # type: ignore[import-not-found]
except ImportError:  # Python 3.10 keeps the historical module name
    import sre_parse as _sre_parser  # type: ignore[import-untyped,no-redef]

OUTPUT_CAP = 10_000
PATCH_CAP = 50_000
PATCH_IGNORE: tuple[str, ...] = (
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    "*.egg-info/",
    "build/",
    "dist/",
)
TEST_TIMEOUT_S = 600.0
COMMAND_TIMEOUT_S = 120.0
TAIL_CHARS = 2000
LIST_LIMIT = 500
SEARCH_LINE_CAP = 2000
SEARCH_HIT_CAP = 200
PATCH_ADD_CHUNK = 100  # git add -N argv chunk size (very many paths)
STREAM_CAP_BYTES = 4 * 1024 * 1024  # kept per stream; the rest is counted
SCAN_TIMEOUT_S = 30
SCAN_CAP_BYTES = 64 * 1024 * 1024  # One scan can span many source files.
DRAIN_GRACE_S = 2.0  # Seconds allowed for output to finish.

mcp = FastMCP("swebench-tools")


@dataclass(frozen=True)
class CommandResult:
    """Captured child output (bounded, UTF-8 errors-replaced decode)."""

    exit_code: int
    stdout: str
    stderr: str
    dropped_bytes: int
    abandoned: bool


class CommandTimeout(Exception):
    """A child command exceeded its timeout (not a tool error)."""

    def __init__(
        self, stdout: str, stderr: str, dropped_bytes: int, abandoned: bool
    ) -> None:
        super().__init__("command timed out")
        self.stdout = stdout
        self.stderr = stderr
        self.dropped_bytes = dropped_bytes
        self.abandoned = abandoned


_BASE_COMMITS: dict[str, str | None] = {}
_BASE_CAPTURED_ROOTS: set[str] = set()
_BASE_COMMIT_LOCK = threading.Lock()
_DOCKER_BASES: dict[tuple[str, str], str | None] = {}


class Backend(Protocol):
    """The typed I/O seam every tool depends on; full contract: ADR-0009.

    All path arguments are DISPLAY PATHS: absolute forward-slash
    strings under the testbed root, exactly as tool outputs print
    them; the Docker backend (T23) must reproduce this contract
    exactly so outputs keep the same shapes across modes. Operations:
    confine(raw) -> display path (symlink and dot-dot escapes raise
    ToolError); is_dir/is_repo_top_level -> bool (False also when not
    a repository or git is unavailable); read_text/write_text (UTF-8,
    no newline translation, failures are ToolError); list_files ->
    sorted root-relative paths with only .git filtered; relative_of
    -> root-relative form; iter_python_files -> (display, text)
    pairs in NO guaranteed order (the tools sort); run/run_shell ->
    CommandResult (no shell, child environment without *API_KEY*
    variables, bounded capture, UTF-8 errors-replaced decode,
    strict=True a ToolError on invalid UTF-8). A timeout raises
    CommandTimeout carrying the partial output, never ToolError.
    base_commit -> str | None: the first-captured HEAD per root; a
    Docker backend MUST key this cache by container identity.
    """

    def base_commit(self) -> str | None: ...

    def confine(self, raw: str) -> str: ...

    def is_dir(self, display: str) -> bool: ...

    def is_repo_top_level(self) -> bool: ...

    def read_text(self, display: str) -> str: ...

    def write_text(self, display: str, text: str) -> None: ...

    def list_files(self, directory: str) -> list[str]: ...

    def relative_of(self, display: str) -> str: ...

    def iter_python_files(self) -> Iterator[tuple[str, str]]: ...

    def run(
        self,
        argv: list[str],
        workdir: str,
        stdin: str | None,
        timeout: float,
        *,
        strict: bool = False,
    ) -> CommandResult: ...

    def run_shell(
        self,
        command: str,
        workdir: str,
        timeout: float,
        *,
        strict: bool = False,
    ) -> CommandResult: ...


class LocalBackend:
    """Local backend: direct host-filesystem and subprocess access."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._head_was_unborn = False
        # Eager base capture pins the starting commit before any edit.
        self.base_commit()

    def confine(self, raw: str) -> str:
        """Normalize then confine under the root; return the display."""
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError) as exc:
            # A NUL byte makes resolve raise ValueError, not OSError.
            raise ToolError(f"invalid path: {raw!r}") from exc
        if resolved != self.root and self.root not in resolved.parents:
            raise ToolError(f"path escapes the testbed root: {raw}")
        return resolved.as_posix()

    def is_dir(self, display: str) -> bool:
        return Path(display).is_dir()

    def is_repo_top_level(self) -> bool:
        """False also when the testbed is not a repository."""
        try:
            result = self.run(
                ["git", "rev-parse", "--show-toplevel"],
                ".",
                None,
                COMMAND_TIMEOUT_S,
            )
        except (ToolError, CommandTimeout):
            return False
        if result.exit_code != 0:
            return False
        top_level = Path(result.stdout.strip()).resolve()
        return top_level == self.root

    def read_text(self, display: str) -> str:
        try:
            st = os.stat(display)
        except (OSError, ValueError) as exc:
            # ValueError: a NUL byte in the path is not an OSError.
            raise ToolError(f"cannot read {display}: {exc}") from exc
        if not stat_module.S_ISREG(st.st_mode):
            # Specials block on open and would wedge the event loop.
            raise ToolError(f"not a regular file: {display}")
        try:
            with open(display, "r", encoding="utf-8", newline="") as fh:
                return fh.read()
        except UnicodeDecodeError as exc:
            raise ToolError(
                f"cannot decode {display} as UTF-8: {exc}"
            ) from exc
        except OSError as exc:
            raise ToolError(f"cannot read {display}: {exc}") from exc

    def write_text(self, display: str, text: str) -> None:
        try:
            st = os.stat(display)
        except FileNotFoundError:
            st = None  # creating a new file is fine
        except (OSError, ValueError) as exc:
            # ValueError: a NUL byte in the path is not an OSError.
            raise ToolError(f"cannot write {display}: {exc}") from exc
        if st is not None and not stat_module.S_ISREG(st.st_mode):
            raise ToolError(f"not a regular file: {display}")
        try:
            with open(display, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        except OSError as exc:
            raise ToolError(f"cannot write {display}: {exc}") from exc

    def list_files(self, directory: str) -> list[str]:
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(
            directory, followlinks=False
        ):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
            for name in sorted(filenames):
                rel = (Path(dirpath) / name).relative_to(self.root).as_posix()
                # .git is filtered as a COMPONENT, not a prefix.
                if ".git" in Path(rel).parts:
                    continue
                matches.append(rel)
        return sorted(matches)

    def relative_of(self, display: str) -> str:
        prefix = self.root.as_posix().rstrip("/") + "/"
        if display.startswith(prefix):
            return display[len(prefix) :]
        return display

    def iter_python_files(self) -> Iterator[tuple[str, str]]:
        for dirpath, dirnames, filenames in os.walk(
            self.root, followlinks=False
        ):
            dirnames[:] = sorted(
                d for d in dirnames if d != ".git" and not _dir_pruned(d)
            )
            for name in sorted(filenames):
                if not name.endswith(".py"):
                    continue
                full = Path(dirpath) / name
                # A file symlink escaping the root is out of scope.
                resolved = full.resolve()
                if resolved != self.root and self.root not in resolved.parents:
                    continue
                # Non-regular files would block on open.
                try:
                    st = full.stat()
                except OSError:
                    continue
                if not stat_module.S_ISREG(st.st_mode):
                    continue
                if _file_ignored(full.relative_to(self.root).as_posix()):
                    continue
                try:
                    # No newline translation: line numbers match read_file.
                    with open(full, "r", encoding="utf-8", newline="") as fh:
                        text = fh.read()
                except (UnicodeDecodeError, OSError):
                    continue
                yield full.as_posix(), text

    def base_commit(self) -> str | None:
        key = self.root.as_posix()
        with _BASE_COMMIT_LOCK:
            if key in _BASE_CAPTURED_ROOTS:
                return _BASE_COMMITS[key]
        commit = self._capture_head_commit()
        with _BASE_COMMIT_LOCK:
            # Only a commit or a confirmed unborn HEAD is cached;
            # unknown failures retry.
            if commit is not None or self._head_was_unborn:
                _BASE_COMMITS[key] = commit
                _BASE_CAPTURED_ROOTS.add(key)
        return commit

    def _capture_head_commit(self) -> str | None:
        self._head_was_unborn = False
        try:
            # git searches upward: a non-top-level testbed is unknown.
            top = self.run(
                ["git", "rev-parse", "--show-toplevel"],
                ".",
                None,
                COMMAND_TIMEOUT_S,
            )
            if top.exit_code != 0:
                return None
            if Path(top.stdout.strip()).resolve() != self.root:
                return None
            result = self.run(
                ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
                ".",
                None,
                COMMAND_TIMEOUT_S,
            )
        except (ToolError, CommandTimeout):
            return None
        if result.exit_code == 0:
            return result.stdout.strip() or None
        if result.exit_code == 1 and not result.stderr.strip():
            # git ran inside a repository: an unborn HEAD, permanent.
            self._head_was_unborn = True
        return None

    def run(
        self,
        argv: list[str],
        workdir: str,
        stdin: str | None,
        timeout: float,
        *,
        strict: bool = False,
    ) -> CommandResult:
        if not argv:
            raise ToolError("argv must not be empty")
        return _spawn_and_capture(
            argv,
            shell=False,
            cwd=self.root if workdir == "." else Path(workdir),
            stdin=stdin,
            timeout=timeout,
            strict=strict,
            fail_label=argv[0],
        )

    def run_shell(
        self,
        command: str,
        workdir: str,
        timeout: float,
        *,
        strict: bool = False,
    ) -> CommandResult:
        return _spawn_and_capture(
            command,
            shell=True,
            cwd=self.root if workdir == "." else Path(workdir),
            stdin=None,
            timeout=timeout,
            strict=strict,
            fail_label="command",
        )


def _spawn_and_capture(
    args: list[str] | str,
    *,
    shell: bool,
    cwd: Path | None,
    stdin: str | None,
    timeout: float,
    strict: bool,
    fail_label: str,
    docker_deadline: float | None = None,
    stdout_limit: int | None = None,
) -> CommandResult:
    """Start the command, send its input, and collect its output.

    Start -> launch a child process on the host. For a container command,
    the child is Docker CLI, which runs the command inside the container.
    Input -> if provided, send UTF-8 bytes to the child's stdin.
    Output -> read stdout and stderr separately, with a byte limit for each.
    Return -> exit code, output text, bytes dropped, and whether a reader
    was still running when we stopped waiting.

    On timeout, raise CommandTimeout with the output read so far.
    Raise ToolError if the process cannot start or strict decoding fails.
    """
    try:
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=shell,
            start_new_session=True,
            env=_child_env(),
        )
    except OSError as exc:
        raise ToolError(f"cannot run {fail_label}: {exc}") from exc
    out_buf: list[bytes] = []
    err_buf: list[bytes] = []
    dropped_out = [0]
    dropped_err = [0]
    assert proc.stdout is not None and proc.stderr is not None
    readers = [
        threading.Thread(
            target=_drain_stream,
            args=(proc.stdout, out_buf, dropped_out, stdout_limit),
            daemon=True,
        ),
        threading.Thread(
            target=_drain_stream,
            args=(proc.stderr, err_buf, dropped_err),
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()
    # The stdin write can block forever; keep it off the timed wait.
    if stdin is not None and proc.stdin is not None:
        payload = stdin.encode("utf-8")

        def _write_stdin() -> None:
            try:
                proc.stdin.write(payload)  # type: ignore[union-attr]
                proc.stdin.close()  # type: ignore[union-attr]
            except OSError:
                pass  # the child exited before reading stdin

        writer = threading.Thread(target=_write_stdin, daemon=True)
        writer.start()
    elif proc.stdin is not None:
        try:
            proc.stdin.close()  # EOF for children reading stdin
        except OSError:
            pass
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
    # After the process exits or we kill it, give both readers up to
    # 2 more seconds total to read any remaining stdout and stderr.
    drain_deadline = time.monotonic() + DRAIN_GRACE_S
    for reader in readers:
        remaining = drain_deadline - time.monotonic()
        if remaining > 0:
            reader.join(remaining)
    if timed_out:
        # Reap the killed child; ignore this wait's own expiry.
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
    raw_out = b"".join(out_buf)
    raw_err = b"".join(err_buf)
    dropped_total = dropped_out[0] + dropped_err[0]
    abandoned = any(reader.is_alive() for reader in readers)
    stdout = raw_out.decode("utf-8", errors="replace")
    stderr = raw_err.decode("utf-8", errors="replace")
    # GNU timeout kills its own process group (128 + SIGKILL = 137).
    # Preserve an explicit exit 137 if it arrived before the deadline.
    if docker_deadline is not None and proc.returncode == 137:
        timed_out = timed_out or time.monotonic() >= docker_deadline
    if timed_out:
        # A timeout wins over the strict encoding check.
        raise CommandTimeout(stdout, stderr, dropped_total, abandoned)
    if strict:
        for label, raw in (("stdout", raw_out), ("stderr", raw_err)):
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ToolError(
                    f"command {label} is not valid UTF-8: {exc}"
                ) from exc
    return CommandResult(
        exit_code=proc.returncode if proc.returncode is not None else -1,
        stdout=stdout,
        stderr=stderr,
        dropped_bytes=dropped_total,
        abandoned=abandoned,
    )


def _drain_stream(
    pipe: IO[bytes],
    sink: list[bytes],
    dropped: list[int],
    limit: int | None = None,
) -> None:
    """Drain a pipe to EOF, counting bytes beyond the capture limit."""
    if limit is None:
        limit = STREAM_CAP_BYTES
    reader = cast(io.BufferedReader, pipe)  # Popen PIPE is buffered
    kept = 0
    while True:
        # read1 takes what is available; never blocks on a full chunk.
        chunk = reader.read1(65536)
        if not chunk:
            return
        if kept < limit:
            keep = chunk[: limit - kept]
            sink.append(keep)
            # Credit only bytes actually kept.
            kept += len(keep)
            dropped[0] += len(chunk) - len(keep)
        else:
            dropped[0] += len(chunk)


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the child's process group (descendants included)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


# Run once per scan. Send one JSON line per file so embedded newlines
# and quotes survive the trip from the container to the host.
_SCAN_FILES = """
import fnmatch
import json
import os
import sys
from pathlib import Path

directory, mode, *ignored = sys.argv[1:]
for parent, dirs, names in os.walk(directory, followlinks=False):
    if ".git" in dirs:
        dirs.remove(".git")
    if mode == "python":
        # Skip directories that match any ignore pattern (e.g. build*).
        dirs[:] = [d for d in dirs if not any(
            fnmatch.fnmatch(d, pattern) for pattern in ignored
        )]
    for name in names:
        path = Path(parent) / name
        if mode == "list":
            print(json.dumps(str(path)))
        elif name.endswith(".py") and path.is_file():
            try:
                text = path.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            print(json.dumps([str(path), text]))
"""


class DockerBackend:
    """Use the running container selected by AGENT_CONTAINER."""

    def __init__(self, container_id: str, root: str) -> None:
        """Store the container identifier and its normalized project root.

        For example, box-a and /testbed/pkg/.. select /testbed in box-a.
        Raise ToolError if the identifier is invalid, the root is relative
        or contains NUL, or the directory check in the container fails.
        """
        # Start with a letter or digit. Then allow _, . and - too.
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", container_id):
            raise ToolError("Invalid AGENT_CONTAINER")
        # Require a leading slash and reject NUL anywhere in the root.
        if not posixpath.isabs(root) or "\x00" in root:
            raise ToolError("TESTBED_PATH must be an absolute container path")
        self.container_id = container_id
        # Example root: "//testbed/pkg/.."
        # lstrip("/") removes leading slashes -> "testbed/pkg/..".
        # "/" + ... puts back one slash -> "/testbed/pkg/..".
        # normpath collapses pkg/.. -> "/testbed".
        self.root = posixpath.normpath("/" + root.lstrip("/"))
        # Check the directory in this container, even if it is absent locally.
        if not self.is_dir(self.root):
            raise ToolError(
                f"TESTBED_PATH is not an existing directory: {root}"
            )

        # Pin HEAD before the first tool can edit files or commit changes.
        self.base_commit()

    def confine(self, raw: str) -> str:
        """Return the normalized absolute path within the project root.

        For root /testbed, pkg/core.py returns /testbed/pkg/core.py.
        Raise ToolError if the input contains NUL or if the normalized
        path is outside the root, such as ../outside becoming /outside.
        This check uses path strings. The caller checks file existence.
        """
        # Reject a NUL character anywhere in the requested path.
        if "\x00" in raw:
            raise ToolError(f"invalid path: {raw!r}")
        # 1. Join a relative path to the root to make it absolute.
        # With root /testbed, pkg/core.py becomes /testbed/pkg/core.py.
        # If raw is already absolute, join returns it as given.
        path = posixpath.join(self.root, raw)
        # 2. Normalize the path with the same rule used for the root.
        # Keep one leading slash and simplify dot segments.
        # For example, /testbed/pkg/../core.py becomes /testbed/core.py.
        display = posixpath.normpath("/" + path.lstrip("/"))
        # 3. Check that the common directory is the project root.
        # With root /testbed, /testbed-other/core.py shares only /.
        if posixpath.commonpath([self.root, display]) != self.root:
            raise ToolError(f"path escapes the testbed root: {raw}")
        return display

    def relative_of(self, display: str) -> str:
        """Return the path relative to the project root.

        Project root: /testbed
        Before (display): /testbed/pkg/core.py
        After (return value): pkg/core.py

        confine() raises ToolError if the path contains NUL or escapes
        the root. relpath() runs only after that check passes.
        """
        return posixpath.relpath(self.confine(display), self.root)

    def _exec(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        """Run docker exec and return its exit code and output as bytes.

        For example, ("cat", "/testbed/core.py") runs cat in the selected
        container. Nonzero exit codes are returned to the caller.
        Raise ToolError if Docker cannot be started or times out.
        """
        try:
            return subprocess.run(
                ["docker", "exec", self.container_id, *args],
                check=False,  # A failed file test returns exit code 1.
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ToolError(f"docker exec failed: {exc}") from exc

    def _test(self, flag: str, display: str) -> bool:
        """Run the container's test command and interpret its exit code.

        For example, -d checks that the path is a directory. With empty
        stderr, exit code 0 returns True and exit code 1 returns False.
        Raise ToolError if stderr has output, Docker cannot run, or the
        command returns any other exit code.
        """
        result = self._exec("test", flag, display)
        if result.returncode not in (0, 1) or result.stderr:
            raise ToolError(
                result.stderr.decode("utf-8", "replace").strip()
                or f"cannot check {display}"
            )
        return result.returncode == 0

    def is_dir(self, display: str) -> bool:
        """Return whether the path is an existing directory in the container.

        Check the project boundary with confine() before running test -d.
        A missing directory or a regular file returns False. An invalid
        path, an escape from the root, or a Docker failure raises ToolError.
        """
        return self._test("-d", self.confine(display))

    def read_text(self, display: str) -> str:
        """Read a regular file inside the project and return its UTF-8 text.

        Check the project boundary and file type before running cat.
        Raise ToolError for an invalid path, a missing or non-regular
        file, a Docker or read failure, or invalid UTF-8.
        """
        display = self.confine(display)
        if not self._test("-f", display):
            if not self._test("-e", display):
                # Match the local os.stat error, including the quoted path.
                exc = FileNotFoundError(
                    errno.ENOENT, os.strerror(errno.ENOENT), display
                )
                raise ToolError(f"cannot read {display}: {exc}")
            raise ToolError(f"not a regular file: {display}")
        result = self._exec("cat", display)
        if result.returncode:
            detail = result.stderr.decode("utf-8", "replace").strip()
            raise ToolError(f"cannot read {display}: {detail}")
        try:
            return result.stdout.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(
                f"cannot decode {display} as UTF-8: {exc}"
            ) from exc

    def run(
        self,
        argv: list[str],
        workdir: str,
        stdin: str | None,
        timeout: float,
        *,
        strict: bool = False,
        stdout_limit: int | None = None,
    ) -> CommandResult:
        """Run a program in the already-running container without a shell.

        For example, run(["cat"], "pkg", "hello\\n", 5) starts cat in
        /testbed/pkg when the project root is /testbed. Docker sends
        "hello\\n" to cat's standard input. None sends no input.

        Return the program's exit code, stdout, and stderr in CommandResult.
        If the command exceeds its time limit, raise CommandTimeout with
        whatever output was captured before it stopped.
        Raise ToolError if argv is empty, the working directory path contains
        NUL or escapes the project root, Docker cannot be started, or output
        contains invalid UTF-8 with strict=True.
        """
        if not argv:
            raise ToolError("argv must not be empty")
        directory = self.confine(workdir)
        # Example: run(["cat"], "pkg", "hello\n", 5) in box-a.
        # Each row adds to the command above it:
        #   docker exec
        #     + -i                          (let cat read the input)
        #     + -w /testbed/pkg box-a        (folder, then container)
        #     + timeout -s KILL -- 5 cat     (run cat for up to 5 seconds)
        # Input: "hello\n" -> cat -> stdout: "hello\n".
        command = ["docker", "exec"]
        if stdin is not None:
            command.append("-i")  # Add one list item.
        command.extend(["-w", directory, self.container_id])  # Add each item.
        command.extend(["timeout", "-s", "KILL", "--", str(timeout), *argv])
        return _spawn_and_capture(
            command,
            shell=False,
            cwd=None,  # -w defaults to the project root (e.g. /testbed).
            stdin=stdin,
            # With timeout=5, cat has 5 seconds inside the container.
            # On the host, Python waits up to 5 + 2 = 7 seconds for
            # docker exec to exit. The reader wait starts after that.
            timeout=timeout + DRAIN_GRACE_S,
            strict=strict,
            fail_label="docker exec",
            docker_deadline=time.monotonic() + timeout,
            stdout_limit=stdout_limit,
        )

    def run_shell(
        self,
        command: str,
        workdir: str,
        timeout: float,
        *,
        strict: bool = False,
    ) -> CommandResult:
        """Run a shell command in the container and return its captured output.

        Only the container shell interprets pipes and redirects. A timeout
        raises CommandTimeout with any output collected before the kill.
        """
        return self.run(
            ["sh", "-c", command], workdir, None, timeout, strict=strict
        )

    def write_text(self, display: str, text: str) -> None:
        """Write UTF-8 bytes from stdin to a new or existing regular file.

        Raise ToolError if the normalized path is outside the project or
        the target is a directory, named pipe, device, or other existing
        object that is not a regular file.
        Raise ToolError if the write fails or times out.
        """
        path = self.confine(display)
        if self._test("-e", path) and not self._test("-f", path):
            raise ToolError(f"not a regular file: {path}")
        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())"
        )
        try:
            # -I ignores PYTHON* settings and the user site-packages directory.
            # -S skips the automatic import of site at startup.
            # -c runs the script above. It reads the path from sys.argv[1].
            result = self.run(
                ["python3", "-I", "-S", "-c", script, path],
                ".",  # Run from the container's project root.
                text,  # stdin receives the full edited file from edit_file().
                COMMAND_TIMEOUT_S,  # Time limit in seconds.
            )
        except CommandTimeout as exc:
            raise ToolError(f"write timed out: {path}") from exc
        if result.exit_code:
            raise ToolError(f"cannot write {path}: {result.stderr.strip()}")

    def _scan_files(self, directory: str, mode: str) -> Iterator[str]:
        """Run one scan in the container and yield one JSON line per file.

        In "list" mode each line contains an absolute path.
        In "python" mode it contains [absolute path, full source text].
        Raise ToolError if the scan fails, times out, or returns
        partial output.
        """
        # Keep directory patterns only ("build/", not "*.pyc").
        # Strip the final "/" because os.walk gives us names like "build".
        ignored = [p[:-1] for p in PATCH_IGNORE if p.endswith("/")]
        argv = ["python3", "-I", "-S", "-c", _SCAN_FILES, directory, mode]
        try:
            result = self.run(
                [*argv, *ignored],
                ".",
                None,
                SCAN_TIMEOUT_S,
                stdout_limit=SCAN_CAP_BYTES,
            )
        except CommandTimeout as exc:
            raise ToolError(f"scan timed out: {directory}") from exc
        if result.exit_code:
            raise ToolError(
                f"cannot scan {directory}: {result.stderr.strip()}"
            )
        if result.dropped_bytes or result.abandoned:
            raise ToolError(f"cannot scan {directory}: incomplete output")
        # Iterate without copying all records into a second list.
        for record in re.finditer(r"[^\n]+", result.stdout):
            yield record.group()

    def list_files(self, directory: str) -> list[str]:
        """Return a sorted list of paths under directory,
        relative to the project.

        "list" mode skips .git and lists files without reading their contents.
        For example, /testbed/pkg/core.py becomes pkg/core.py.
        Raise ToolError if the path escapes the project or the scan fails.
        """
        directory = self.confine(directory)
        paths = []
        for record in self._scan_files(directory, "list"):
            rel = self.relative_of(json.loads(record))
            if ".git" not in Path(rel).parts:
                paths.append(rel)
        return sorted(paths)

    def iter_python_files(self) -> Iterator[tuple[str, str]]:
        """Yield each Python file's absolute path and full text
        for code search.

        "python" mode skips .git and ignored directories. It reads regular
        .py files and skips files it cannot read or decode as UTF-8.
        Decode each JSON line into a (path, text) pair and skip ignored paths.
        Raise ToolError if the scan fails.
        """
        for record in self._scan_files(self.root, "python"):
            path, text = json.loads(record)
            if not _file_ignored(self.relative_of(path)):
                yield path, text

    def is_repo_top_level(self) -> bool:
        """Return True only if Git reports self.root as the repository root.

        TESTBED_PATH sets the project directory (self.root). Git can find
        a repository in a parent directory, so a successful command alone
        is not enough. Compare the path Git prints to stdout with self.root.

        For self.root = /testbed/pkg:
        - Git prints /testbed/pkg -> True. The project is the repo root.
        - Git prints /testbed -> False. The repo starts one level above.

        Return False if Git fails or the command times out.
        """
        try:
            result = self.run(
                [
                    "git",  # Run Git inside the container.
                    "rev-parse",  # Ask Git about the current repository.
                    "--show-toplevel",  # Print its absolute root path.
                ],
                ".",  # run() calls confine(".") -> self.root (e.g. /testbed).
                None,  # Send no input to Git via stdin.
                COMMAND_TIMEOUT_S,  # Limit this Git command to 120 seconds.
            )
        except (CommandTimeout, ToolError):
            return False
        return (
            result.exit_code == 0 and result.stdout.rstrip("\n") == self.root
        )

    def base_commit(self) -> str | None:
        """Return the starting Git commit used by get_patch().

        Use the first confirmed result for each container ID and project path:
        - HEAD points to a commit -> save and return its ID. Later commits
          do not change which version get_patch() compares against.
        - No commit yet -> save None and return None. Skip future checks.
        - Check failed -> return None without saving it. Try again on
          the next call.
        """
        key = (self.container_id, self.root)
        with _BASE_COMMIT_LOCK:
            if key in _DOCKER_BASES:
                return _DOCKER_BASES[key]
        if not self.is_repo_top_level():
            return None
        try:
            result = self.run(
                [
                    "git",  # Run Git inside the container.
                    "rev-parse",  # Look up the ID for a Git revision.
                    "--verify",  # Require one valid revision.
                    "--quiet",  # Suppress errors for an unknown revision.
                    "HEAD",  # The current commit. Its ID goes to stdout.
                ],
                ".",  # run() calls confine(".") -> self.root (e.g. /testbed).
                None,  # Send no input to Git via stdin.
                COMMAND_TIMEOUT_S,  # Limit this Git command to 120 seconds.
            )
        except (CommandTimeout, ToolError):
            return None
        commit = result.stdout.strip()
        if result.exit_code == 0 and commit:
            base: str | None = commit
        elif result.exit_code == 1 and not result.stderr.strip():
            base = None  # Git confirmed the repo has no commits yet.
        else:
            return None
        with _BASE_COMMIT_LOCK:
            # The normal tool flow calls this one at a time.
            # Guard against concurrent calls while Git runs outside the lock.
            # If another caller saved a value first, keep and return it.
            # Otherwise, store and return base (a commit ID or None).
            return _DOCKER_BASES.setdefault(key, base)


def get_backend() -> Backend:
    """Return the backend selected by the current environment variables.

    Use LocalBackend when AGENT_CONTAINER is unset. Otherwise, use
    DockerBackend with that container identifier and TESTBED_PATH.
    Raise ToolError if the configuration or project root is unusable.
    """
    container_id = os.environ.get("AGENT_CONTAINER")
    if container_id is None:
        return LocalBackend(_testbed_root())
    return DockerBackend(container_id, _configured_root())


def _configured_root() -> str:
    """Return TESTBED_PATH as configured, or raise ToolError if empty."""
    raw = os.environ.get("TESTBED_PATH")
    if not raw:
        raise ToolError("TESTBED_PATH is not set")
    return raw


def _testbed_root() -> Path:
    """Return the resolved host project directory as a Path.

    Raise ToolError if TESTBED_PATH is unset or points to a path that
    is missing or is not a directory on the host.
    """
    raw = _configured_root()
    root = Path(raw)
    if not root.is_dir():
        raise ToolError(f"TESTBED_PATH is not an existing directory: {raw}")
    return root.resolve()


def _dir_pruned(name: str) -> bool:
    """True when a directory component matches a PATCH_IGNORE dir."""
    for pattern in PATCH_IGNORE:
        if pattern.endswith("/") and fnmatch.fnmatch(name, pattern[:-1]):
            return True
    return False


def _file_ignored(rel: str) -> bool:
    """True when a root-relative path matches PATCH_IGNORE."""
    for pattern in PATCH_IGNORE:
        if pattern.endswith("/"):
            if any(
                fnmatch.fnmatch(part, pattern[:-1])
                for part in Path(rel).parts[:-1]
            ):
                return True
        elif fnmatch.fnmatch(rel, pattern):
            return True
    return False


def _cap_output(text: str) -> str:
    """Keep the first OUTPUT_CAP characters; mark what was dropped."""
    if len(text) <= OUTPUT_CAP:
        return text
    dropped = len(text) - OUTPUT_CAP
    return text[:OUTPUT_CAP] + f"\n[truncated {dropped} chars]"


def _child_env() -> dict[str, str]:
    """Child environment with every *API_KEY* variable dropped."""
    return {
        key: value
        for key, value in os.environ.items()
        if "API_KEY" not in key.upper()
    }


_BUILTIN_NAMES = frozenset(dir(builtins))
_MODULE_DUNDERS = frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__loader__",
        "__spec__",
        "__builtins__",
        "__annotations__",
        "__dict__",
        "__module__",
        "__qualname__",
        "__class__",
    }
)
_KNOWN_NAMES = _BUILTIN_NAMES | _MODULE_DUNDERS


def _collect_bound(node: ast.AST, bound: set[str]) -> None:
    """Record the names a node binds (assignments, targets, patterns)."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            bound.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name != "*":
                bound.add(alias.asname or alias.name)
    elif isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    ):
        bound.add(node.name)
    elif isinstance(node, ast.arg):
        bound.add(node.arg)
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        bound.update(node.names)
    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        if node.name:
            bound.add(node.name)
    elif isinstance(node, ast.MatchMapping):
        if node.rest:
            bound.add(node.rest)
    elif isinstance(node, ast.Name) and isinstance(
        node.ctx, (ast.Store, ast.Del)
    ):
        bound.add(node.id)


def _collect_load(node: ast.AST, loaded: dict[str, int]) -> None:
    """Record the first line on which a name is loaded."""
    if (
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id not in loaded
    ):
        loaded[node.id] = node.lineno


def _undefined_names(text: str) -> dict[str, int]:
    """Map each loaded-but-never-bound name to its first load line."""
    bound: set[str] = set()
    loaded: dict[str, int] = {}
    tree = _parse(text)
    for node in ast.walk(tree):
        _collect_bound(node, bound)
        _collect_load(node, loaded)
    return {
        name: line
        for name, line in sorted(loaded.items(), key=lambda kv: kv[1])
        if name not in bound and name not in _KNOWN_NAMES
    }


def _has_star_import(text: str) -> bool:
    """True when the (already parsed) text has a `from x import *`."""
    for node in ast.walk(_parse(text)):
        if isinstance(node, ast.ImportFrom) and any(
            alias.name == "*" for alias in node.names
        ):
            return True
    return False


@mcp.tool()
def read_file(
    filepath: str, start_line: int = 1, end_line: int | None = None
) -> str:
    """Read a testbed file as cat -n style numbered lines.

    Paths are relative to the testbed root; start_line and end_line
    are 1-based and inclusive.
    """
    if start_line < 1:
        raise ToolError("start_line must be 1 or greater")
    if end_line is not None and end_line < start_line:
        raise ToolError(
            f"end_line ({end_line}) is smaller than start_line ({start_line})"
        )
    backend = get_backend()
    display = backend.confine(filepath)
    text = backend.read_text(display)
    lines = _split_lines(text)
    if start_line > len(lines) and not (start_line == 1 and not lines):
        # An EMPTY file with the default start_line 1 reads as empty;
        # anything else beyond the last line is an error naming the count.
        raise ToolError(
            f"start_line {start_line} is beyond the last line: "
            f"{display} has {len(lines)} lines"
        )
    selected = lines[start_line - 1 : end_line]
    numbered = [
        f"{n}: {line}" for n, line in enumerate(selected, start=start_line)
    ]
    return _cap_output("\n".join(numbered))


@mcp.tool()
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List files under a testbed directory, one path per line, sorted.

    Paths are root-relative; pattern is an fnmatch against them.
    """
    backend = get_backend()
    dir_display = backend.confine(directory)
    if not backend.is_dir(dir_display):
        raise ToolError(f"not a directory: {dir_display}")
    # Matching happens HERE, not in the backend: it gets every file,
    # we apply the fnmatch, the LIST_LIMIT cut, and both markers.
    rel_paths = [
        rel
        for rel in backend.list_files(dir_display)
        if fnmatch.fnmatch(rel, pattern)
    ]
    rel_paths.sort()
    # The character cap cuts the entries block; the files marker is
    # appended LAST so it always survives.
    out = _cap_output("\n".join(rel_paths[:LIST_LIMIT]))
    if len(rel_paths) > LIST_LIMIT:
        out += _files_marker(len(rel_paths) - LIST_LIMIT)
    return out


def _split_lines(text: str) -> list[str]:
    """Split on "\n" only (one trailing CR stripped) — not splitlines."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def _strip_bom(text: str) -> str:
    """Strip one leading U+FEFF — for PARSING only, never for writes."""
    return text.removeprefix("\ufeff")


def _parse(text: str) -> ast.Module:
    """ast.parse with one leading BOM stripped (parsing only)."""
    return ast.parse(_strip_bom(text))


def _files_marker(count: int) -> str:
    """The list_files truncation marker ('1 file', 'N files')."""
    plural = "" if count == 1 else "s"
    return f"\n[truncated {count} file{plural}]"


def _line_at(text: str, lineno: int) -> str:
    """The 1-based line's text with its terminator stripped."""
    lines = _split_lines(text)
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1]
    return ""


def _search_output(
    matches: list[tuple[str, int, str]], skipped: int = 0
) -> str:
    """Join search hits; the hit-cap note, when present, is last."""
    capped = len(matches) > SEARCH_HIT_CAP
    out = _cap_output(
        "\n".join(f"{d}:{n} {line}" for d, n, line in matches[:SEARCH_HIT_CAP])
    )
    if skipped:
        out += (
            f"\n[{skipped} lines longer than {SEARCH_LINE_CAP} "
            "characters were not searched]"
        )
    if capped:
        out += f"\n[capped at {SEARCH_HIT_CAP} hits]"
    return out


@mcp.tool()
def search_code(pattern: str, file_pattern: str = "*") -> str:
    """Search .py files for a regular expression.

    file_pattern is an fnmatch against root-relative paths. Each match
    is a line: /abs/path.py:<line> <content>.
    """
    try:
        parsed = _sre_parser.parse(pattern)
    except re.error as exc:
        raise ToolError(f"invalid pattern: {exc}") from exc
    if _has_nested_repetition(parsed):
        raise ToolError(
            "the pattern has nested repetition (a variable-count "
            "repeat inside another); the backtracking engine has no "
            "timeout — use a simpler pattern"
        )
    if _has_ambiguous_alternation(parsed):
        raise ToolError(
            "the pattern has ambiguous alternation inside a repetition "
            "(alternatives that can match the same text, e.g. (a|aa)+); "
            "the backtracking engine has no timeout — use a simpler pattern"
        )
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid pattern: {exc}") from exc
    backend = get_backend()
    matches: list[tuple[str, int, str]] = []
    skipped = 0
    for display, text in sorted(backend.iter_python_files()):
        if not fnmatch.fnmatch(backend.relative_of(display), file_pattern):
            continue
        for lineno, line in enumerate(_split_lines(text), start=1):
            if len(line) > SEARCH_LINE_CAP:
                skipped += 1
                continue
            if regex.search(line):
                matches.append((display, lineno, line))
                if len(matches) > SEARCH_HIT_CAP:
                    return _search_output(matches, skipped)
    if not matches:
        out = "No matches found"
        if skipped:
            out += (
                f"\n[{skipped} lines longer than {SEARCH_LINE_CAP} "
                "characters were not searched]"
            )
        return out
    return _search_output(matches, skipped)


@mcp.tool()
def search_function_or_class_definition_in_code(name: str) -> str:
    """Find where a function or class is defined in the .py files.

    Methods and nested defs included. Each match is a line:
    /abs/path.py:<line> <content>.
    """
    if not name:
        raise ToolError("name must not be empty")
    backend = get_backend()
    matches: list[tuple[str, int, str]] = []
    for display, text in sorted(backend.iter_python_files()):
        try:
            tree = _parse(text)
        except (SyntaxError, ValueError):
            continue
        defs = [
            node
            for node in ast.walk(tree)
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            )
        ]
        defs.sort(key=lambda node: node.lineno)
        for node in defs:
            if node.name == name:
                matches.append(
                    (display, node.lineno, _line_at(text, node.lineno))
                )
                if len(matches) > SEARCH_HIT_CAP:
                    return _search_output(matches)
    if not matches:
        return f"(no definition found for {name!r})"
    return _search_output(matches)


@mcp.tool()
def find_references(name: str, filepath: str, line: int) -> str:
    """Find whole-word uses of a name in the .py files.

    Matches at the given definition site (filepath, 1-based line) are
    excluded. Each match is a line: /abs/path.py:<line> <content>.
    """
    if not name:
        raise ToolError("name must not be empty")
    if line < 1:
        raise ToolError("line must be 1 or greater")
    backend = get_backend()
    def_display = backend.confine(filepath)
    regex = re.compile(rf"\b{re.escape(name)}\b")
    matches: list[tuple[str, int, str]] = []
    for cand_display, text in sorted(backend.iter_python_files()):
        for lineno, line_text in enumerate(_split_lines(text), start=1):
            if cand_display == def_display and lineno == line:
                continue
            if regex.search(line_text):
                matches.append((cand_display, lineno, line_text))
                if len(matches) > SEARCH_HIT_CAP:
                    return _search_output(matches)
    if not matches:
        return f"(no references found for {name!r})"
    return _search_output(matches)


def _tail(text: str) -> str:
    """The last TAIL_CHARS characters of an output stream."""
    return text[-TAIL_CHARS:]


def _dropped_marker(dropped: int) -> str:
    """Final-line marker naming output bytes lost to the stream cap."""
    if dropped <= 0:
        return ""
    return f"\n[{dropped} bytes of output were not captured]"


_ABANDONED_MARKER = (
    "\n[output capture stopped early: a background process still "
    "holds the output pipe]"
)


_REPEAT_OPS = ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT")


def _has_nested_repetition(parsed: Any) -> bool:
    """True when a variable-count repeat nests another one."""

    def walk(sub: Any, inside_variable: bool) -> bool:
        for op, av in sub:
            name = getattr(op, "name", "")
            if name in _REPEAT_OPS:
                low, high, body = av
                variable = low != high
                if variable and inside_variable:
                    return True
                if walk(body, inside_variable or variable):
                    return True
            elif name in (
                "SUBPATTERN",
                "ATOMIC_GROUP",
                "ASSERT",
                "ASSERT_NOT",
            ):
                if walk(av[-1], inside_variable):
                    return True
            elif name == "BRANCH" and any(
                walk(branch, inside_variable) for branch in av[1]
            ):
                return True
        return False

    return walk(parsed, False)


def _has_ambiguous_alternation(parsed: Any) -> bool:
    """True when a variable-count repeat holds an ambiguous alternation."""

    def lead(sub: Any) -> tuple[str, bool]:
        """Leading literal chars of a branch; True when uncomparable."""
        chars: list[str] = []
        for op, av in sub:
            name = getattr(op, "name", "")
            if name == "LITERAL":
                chars.append(chr(av))
            elif name in ("SUBPATTERN", "ATOMIC_GROUP"):
                inner, opaque = lead(av[-1])
                chars.extend(inner)
                if opaque:
                    return "".join(chars), True
            else:
                # IN/ANY/CATEGORY/repeat/assert/branch: cannot compare.
                return "".join(chars), True
        return "".join(chars), False

    def walk(sub: Any, inside_variable: bool) -> bool:
        for op, av in sub:
            name = getattr(op, "name", "")
            if name in _REPEAT_OPS:
                low, high, body = av
                if walk(body, inside_variable or low != high):
                    return True
            elif name in (
                "SUBPATTERN",
                "ATOMIC_GROUP",
                "ASSERT",
                "ASSERT_NOT",
            ):
                if walk(av[-1], inside_variable):
                    return True
            elif name == "BRANCH":
                branches = av[1]
                if inside_variable and len(branches) >= 2:
                    leads = [lead(branch) for branch in branches]
                    # An empty or equal lead is a prefix of the other;
                    # an uncomparable lead counts as overlapping.
                    for i, (a, bad_a) in enumerate(leads):
                        for b, bad_b in leads[i + 1 :]:
                            if (
                                bad_a
                                or bad_b
                                or a.startswith(b)
                                or b.startswith(a)
                            ):
                                return True
                if any(walk(branch, inside_variable) for branch in branches):
                    return True
        return False

    return walk(parsed, False)


def _cap_section(text: str, limit: int, *, keep_end: bool) -> str:
    """Cap one section: stdout keeps its head, stderr its tail."""
    if len(text) <= limit:
        return text
    dropped = len(text) - limit
    if keep_end:
        return f"[truncated {dropped} chars]\n{text[-limit:]}"
    return f"{text[:limit]}\n[truncated {dropped} chars]"


@mcp.tool()
def run_tests() -> str:
    """Run the testbed's eval script (600 s limit) and return the exit
    code plus the last 2000 characters of its output.

    A timeout is a normal result, not an error.
    """
    raw = os.environ.get("EVAL_SCRIPT_PATH")
    if not raw:
        raise ToolError("EVAL_SCRIPT_PATH is not set")
    backend = get_backend()
    try:
        result = backend.run(["bash", raw], ".", None, TEST_TIMEOUT_S)
    except CommandTimeout as exc:
        head = f"Timed out after {TEST_TIMEOUT_S:g} s"
        body = _cap_output(f"{head}\n\n{_tail(exc.stdout + exc.stderr)}")
        return (
            body
            + _dropped_marker(exc.dropped_bytes)
            + (_ABANDONED_MARKER if exc.abandoned else "")
        )
    report = (
        f"Exit code: {result.exit_code}\n\n"
        f"{_tail(result.stdout + result.stderr)}"
    )
    # Markers go AFTER the character cap so they can never be swallowed.
    return (
        _cap_output(report)
        + _dropped_marker(result.dropped_bytes)
        + (_ABANDONED_MARKER if result.abandoned else "")
    )


@mcp.tool()
def run_command(command: str, workdir: str = ".") -> str:
    """Run a shell command in the testbed (120 s limit).

    Returns the exit code plus STDOUT and STDERR sections; workdir is
    relative to the testbed root.
    """
    if not command:
        raise ToolError("command must not be empty")
    backend = get_backend()
    dir_display = backend.confine(workdir)
    if not backend.is_dir(dir_display):
        raise ToolError(f"not a directory: {dir_display}")
    limit = OUTPUT_CAP // 2

    def _sections(out: str, err: str) -> str:
        # Strip trailing CR/LF: CRLF output never leaves a bare \r.
        stripped_out = out.rstrip("\r\n")
        stripped_err = err.rstrip("\r\n")
        return (
            f"STDOUT:\n"
            f"{_cap_section(stripped_out, limit, keep_end=False)}\n\n"
            f"STDERR:\n"
            f"{_cap_section(stripped_err, limit, keep_end=True)}"
        )

    try:
        result = backend.run_shell(command, dir_display, COMMAND_TIMEOUT_S)
    except CommandTimeout as exc:
        head = f"Timed out after {COMMAND_TIMEOUT_S:g} s"
        body = f"{head}\n\n{_sections(exc.stdout, exc.stderr)}"
        # Markers go AFTER the section caps so they can never be swallowed.
        return (
            body
            + _dropped_marker(exc.dropped_bytes)
            + (_ABANDONED_MARKER if exc.abandoned else "")
        )
    report = (
        f"Exit code: {result.exit_code}\n\n"
        f"{_sections(result.stdout, result.stderr)}"
    )
    return (
        report
        + _dropped_marker(result.dropped_bytes)
        + (_ABANDONED_MARKER if result.abandoned else "")
    )


@mcp.tool()
def get_patch() -> str:
    """Return the complete testbed diff, untracked files included.

    The patch is against the starting commit, returned verbatim; a
    clean tree returns "No changes detected".
    """
    backend = get_backend()
    if not backend.is_repo_top_level():
        # git searches upward: never act on an outer repository.
        raise ToolError("the testbed is not a git repository root")
    base = backend.base_commit()

    def _git(argv: list[str], *, strict: bool = False) -> str:
        try:
            result = backend.run(
                argv, ".", None, COMMAND_TIMEOUT_S, strict=strict
            )
        except CommandTimeout as exc:
            raise ToolError(
                f"git timed out after {COMMAND_TIMEOUT_S:g} s"
            ) from exc
        if result.dropped_bytes > 0:
            raise ToolError("git output exceeded the capture limit")
        if result.exit_code != 0:
            raise ToolError(f"git failed: {_tail(result.stderr)}")
        return result.stdout

    listed = _git(["git", "ls-files", "--others", "--exclude-standard", "-z"])
    kept = [
        p
        for p in listed.split("\x00")
        if p and "\ufffd" not in p and not _file_ignored(p)
    ]
    for start in range(0, len(kept), PATCH_ADD_CHUNK):
        chunk = kept[start : start + PATCH_ADD_CHUNK]
        # --literal-pathspecs: glob-metacharacter names stay literal.
        _git(["git", "--literal-pathspecs", "add", "-N", "--"] + chunk)
    diff_argv = [
        "git",
        "-c",
        "core.fileMode=false",
        "-c",
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "-c",
        "diff.renames=true",
        "-c",
        "diff.context=3",
        "-c",
        "core.autocrlf=false",
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
    ]
    if base is None:
        # No commits yet: diff against the empty tree (staged files show).
        empty_tree = _git(
            ["git", "hash-object", "-t", "tree", "--stdin"], strict=False
        ).strip()
        if empty_tree:
            diff_argv.append(empty_tree)
    else:
        diff_argv.append(base)
    diff = _git(diff_argv, strict=True)
    if not diff:
        return "No changes detected"
    if len(diff) > PATCH_CAP:
        raise ToolError(
            f"patch is {len(diff)} characters, over the cap of {PATCH_CAP}"
        )
    return diff


@mcp.tool()
def edit_file(filepath: str, old_str: str, new_str: str) -> str:
    """Replace every occurrence of old_str with new_str in a file.

    Returns the replacement count, then syntax and lint feedback for
    .py files.
    """
    if not old_str:
        raise ToolError("old_str must not be empty")
    backend = get_backend()
    display = backend.confine(filepath)
    pre_text = backend.read_text(display)
    original_old_str = old_str
    count = pre_text.count(old_str)
    # A consistently-CRLF file converts bare line feeds in the arguments.
    consistently_crlf = "\n" in pre_text and pre_text.count(
        "\n"
    ) == pre_text.count("\r\n")
    if consistently_crlf and "\n" in old_str + new_str:
        # Convert bare line feeds so CRLF files keep their endings.
        bare_lf = re.compile(r"(?<!\r)\n")
        old_str = bare_lf.sub("\r\n", old_str)
        new_str = bare_lf.sub("\r\n", new_str)
        count = pre_text.count(old_str)
    if count == 0:
        # Quote the original argument the caller typed.
        raise ToolError(f"old_str not found: {original_old_str[:200]!r}")
    new_text = pre_text.replace(old_str, new_str)
    backend.write_text(display, new_text)
    report = [f"Replaced {count} occurrence(s)"]
    if not display.endswith(".py"):
        return _cap_output("\n".join(report))
    try:
        _parse(new_text)
    except SyntaxError as exc:
        line = exc.lineno or 0
        report.append(
            f"SYNTAX ERROR introduced: {exc.msg} (line {line}) — fix it"
        )
        return _cap_output("\n".join(report))
    except ValueError as exc:
        # e.g. a NUL byte: ast.parse raises ValueError, with no line.
        report.append(f"SYNTAX ERROR introduced: {exc} — fix it")
        return _cap_output("\n".join(report))
    report.append("syntax OK")
    if _has_star_import(new_text):
        return _cap_output("\n".join(report))
    pre_violations: dict[str, int] | None
    try:
        pre_violations = _undefined_names(pre_text)
    except (SyntaxError, ValueError):
        pre_violations = None
    for name, line in _undefined_names(new_text).items():
        if pre_violations is not None and name in pre_violations:
            continue
        report.append(f"LINT VIOLATION: undefined name '{name}' (line {line})")
    return _cap_output("\n".join(report))


def main() -> None:
    """Serve swebench-tools: stdio by default, "http" for streamable HTTP."""
    if len(sys.argv) > 1 and sys.argv[1] == "http":
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
