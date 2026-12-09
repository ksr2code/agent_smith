"""SWE-bench MCP tools (T10) — the FastMCP server "swebench-tools".

The nine tools are thin: matching, formatting, and output caps live
host-side in this module, while ALL file and process access goes
through one typed I/O seam, the Backend Protocol. Tool bodies handle
only strings and Backend operations — no Path, no resolve or is-dir
checks, no subprocess — so any backend that satisfies the Protocol
plugs in without touching tool logic (LocalBackend here; the Docker
backend selected by AGENT_CONTAINER arrives with T23 and must
reproduce the same operation contract, so outputs keep the same
shapes and formatting across modes; absolute path prefixes reflect
each mode's root — ADR-0009).

Every path argument is a DISPLAY PATH confined under TESTBED_PATH,
which the backend factory reads from the environment on every call
(never cached, never hardcoded). In local mode confinement is
resolve()-then-parents, so symlinks and dot-dot escapes are denied
with a tool error. Tool errors raise ToolError (FastMCP marks the
call isError). Child commands never receive environment variables
whose name contains API_KEY; a child-command timeout is a
CommandTimeout carrying the partial output, and the tool layer shapes
the returned observation. The search tools sort their matches by
display path and line, so output never depends on the backend's
enumeration order.

The tools: read_file (cat -n style), edit_file (replace + syntax and
lint feedback), list_files, the search trio (search_code,
search_function_or_class_definition_in_code, find_references —
/abs/path.py:N <line> per match), run_tests (the eval script),
get_patch (complete testbed diff), run_command.

Transports: stdio is the default — running this module serves it;
the single argument "http" serves streamable HTTP instead. Both
transports expose the same tool surface, and the functions stay
plainly importable for direct testing.
"""

import ast
import builtins
import fnmatch
import io
import os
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
PATCH_ADD_CHUNK = 100  # git add -N argv chunk size (very many paths)
STREAM_CAP_BYTES = 4 * 1024 * 1024  # kept per stream; the rest is counted
DRAIN_GRACE_S = 2.0  # post-kill deadline for reader threads

mcp = FastMCP("swebench-tools")


@dataclass(frozen=True)
class CommandResult:
    """Captured child output (bounded, decode policy pinned).

    stdout and stderr are the captured bytes decoded as UTF-8 with
    errors replaced by the replacement character, NO newline
    translation; dropped_bytes counts bytes read but not kept because
    they exceeded STREAM_CAP_BYTES; abandoned is True when a reader
    thread was still alive after the drain grace (bytes that arrived
    after the grace are neither captured nor counted).
    """

    exit_code: int
    stdout: str
    stderr: str
    dropped_bytes: int
    abandoned: bool


class CommandTimeout(Exception):
    """A child command exceeded its timeout — NOT a tool error.

    Carries the captured stdout and stderr (same decode policy as
    CommandResult), dropped_bytes, and the abandoned flag. Raised by
    the backend; the TOOL layer decides the shape of the returned
    observation (protocol §5: only service or configuration failures
    are tool errors).
    """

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


class Backend(Protocol):
    """The typed I/O seam every tool depends on.

    All path arguments are DISPLAY PATHS: absolute forward-slash
    strings under the testbed root, exactly as tool outputs print
    them. The Docker backend (T23) must reproduce this contract
    exactly so tool outputs keep the same shapes and formatting
    across modes; absolute path prefixes reflect each mode's root.
    Two
    invariants the callers rely on: the base-commit capture is per
    process per root, and the server is started ONCE PER TASK — T23
    and T24 must keep one server process per task:

    - confine(raw) -> display path: normalize then confine under the
      root; symlink and dot-dot escapes raise ToolError. Local mode
      resolves against the host root; Docker mode confines lexically
      inside the container.
    - is_dir(display) -> bool: existence is checked against the
      backend's own filesystem (inside the container in Docker mode).
    - is_repo_top_level() -> bool: whether the testbed IS the top
      level of its repository (git's show-toplevel compared as
      resolved paths). False also when the testbed is not a
      repository or git is unavailable — nothing outside the testbed
      may ever be written.
    - read_text(display) -> str: UTF-8 text with line endings
      preserved byte-for-byte; decode or read failures are ToolError.
    - write_text(display, text) -> None: UTF-8, no newline
      translation; OS failures are ToolError.
    - list_files(directory) -> list[str]: every file under directory
      as a root-relative path, sorted, with the .git directory
      filtered out and nothing else — matching, ordering across
      files, and capping happen in the tool layer.
    - relative_of(display) -> str: the root-relative form of a
      display path.
    - iter_python_files() -> Iterator[tuple[str, str]]: pairs of
      (display path, text) for every .py file under the root,
      skipping the .git directory, PATCH_IGNORE entries, file
      symlinks that resolve outside the root, NON-REGULAR files
      (named pipes and devices block on open), and files that do not
      decode as UTF-8. The enumeration ORDER is not part
      of this contract — the tools sort their matches.
    - run(argv, workdir, stdin, timeout, *, strict=False) ->
      CommandResult: argv run with NO shell; workdir "." names the
      testbed root, anything else is a display path; stdin is UTF-8
      text written and closed before waiting (None = closed at once);
      the child environment is filtered (no *API_KEY* variables); the
      child runs in its own process group. stdin must stay small
      (pipe-buffer sized) and is written and closed before waiting —
      no tool passes stdin today. Capture is bounded: two
      daemon reader threads drain the pipes to EOF (reading whatever
      is available instead of blocking on a full chunk), keeping at
      most STREAM_CAP_BYTES per stream and counting the rest in
      dropped_bytes; the timeout kills the whole tree and bounds the
      drain (DRAIN_GRACE_S; threads still alive are abandoned). A
      descendant that outlives a NORMAL exit is neither reaped nor
      killed (an agent may legitimately background a server): output
      that arrived before the grace is captured, and anything after
      it is neither captured nor counted — the results carry the
      abandoned flag so the tool layer can say so, and such a call
      costs the drain grace; the abandoned reader threads and their
      two descriptors are reclaimed when the descendant exits.
      stdout/stderr decode as UTF-8 with errors replaced and NO
      newline translation; strict=True raises ToolError instead when
      a stream is not valid UTF-8. A timeout raises CommandTimeout
      carrying the same fields — never ToolError. OS-level spawn
      failures are ToolError.
    - run_shell(command, workdir, timeout, *, strict=False) -> same
      shape, decode policy, bounded capture, and timeout semantics:
      the only shell case (sh -c style), for run_command (run_tests
      runs bash with argv through run).
    - base_commit() -> str | None: the commit HEAD pointed to when
      this backend's root was FIRST constructed in this process (the
      local backend captures eagerly at construction, once per
      resolved root, with this accessor as the lazy fallback). A
      confirmed unborn HEAD caches as None permanently for the root;
      an unknown failure is not cached and retried later. None when
      there is no commit. Never raises. A DOCKER BACKEND MUST KEY ITS
      BASE-COMMIT CACHE BY CONTAINER IDENTITY: the in-container root
      is the same string across tasks, and a stale base yields a
      wrong patch.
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
    """Local backend: direct host-filesystem and subprocess access.

    The root is a resolved host Path fixed at construction (the
    factory re-reads TESTBED_PATH per call, so nothing survives
    across calls). Confinement is resolve()-then-parents; existence
    checks and file I/O run against the host; base_commit captures
    once per resolved root into a process-level map guarded by a
    lock, implemented with git run through this backend (no shell).
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._head_was_unborn = False
        # Eager base capture: the FIRST construction for a root fixes
        # the starting commit (before the agent can commit anything),
        # so get_patch stays complete. A failing capture yields None
        # and never breaks a tool.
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
        """Whether the testbed IS the top level of its repository.

        git searches upward for a repository: when the testbed is a
        plain directory inside one, commands would act on the OUTER
        repository's index and history. False also when the testbed
        is not a repository or git is unavailable.
        """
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
            # Named pipes and other specials BLOCK on open until a
            # peer appears; a tool call occupies the event loop, so
            # one such file would wedge the server.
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
                # .git is filtered as a COMPONENT, so listing the .git
                # directory itself returns nothing too.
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
        # Enumeration order: sorted directory names depth-first, files
        # sorted within each directory (os.walk top-down). NOT part of
        # the contract — the tools sort their matches.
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
                # A file symlink pointing outside the root takes the
                # search scope with it: skip the escape.
                resolved = full.resolve()
                if resolved != self.root and self.root not in resolved.parents:
                    continue
                # Non-regular files (named pipes, devices) BLOCK on
                # open: they never enter the search scope.
                try:
                    st = full.stat()
                except OSError:
                    continue
                if not stat_module.S_ISREG(st.st_mode):
                    continue
                if _file_ignored(full.relative_to(self.root).as_posix()):
                    continue
                try:
                    # Same newline policy as direct reads (no
                    # translation): line numbers must agree between
                    # the search scope and read_file.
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
            # Only a COMMIT or a confirmed UNBORN HEAD is cached
            # permanently per root; an unknown failure (git missing,
            # not a repository, timeout) is retried on the next
            # construction for that root.
            if commit is not None or self._head_was_unborn:
                _BASE_COMMITS[key] = commit
                _BASE_CAPTURED_ROOTS.add(key)
        return commit

    def _capture_head_commit(self) -> str | None:
        self._head_was_unborn = False
        try:
            # git searches upward: a testbed that is NOT a repository
            # top level is an UNKNOWN outcome (never cached, never
            # acted on), whatever the outer repository looks like.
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
            # git ran INSIDE a repository and HEAD does not resolve:
            # an unborn HEAD, permanent for this root.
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
        return self._spawn_and_capture(
            argv, False, workdir, stdin, timeout, strict, argv[0]
        )

    def run_shell(
        self,
        command: str,
        workdir: str,
        timeout: float,
        *,
        strict: bool = False,
    ) -> CommandResult:
        return self._spawn_and_capture(
            command, True, workdir, None, timeout, strict, "command"
        )

    def _spawn_and_capture(
        self,
        args: list[str] | str,
        shell: bool,
        workdir: str,
        stdin: str | None,
        timeout: float,
        strict: bool,
        fail_label: str,
    ) -> CommandResult:
        """Spawn in BYTES mode; capture with bounded, threaded drains."""
        try:
            proc = subprocess.Popen(
                args,
                cwd=self.root if workdir == "." else Path(workdir),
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
                args=(proc.stdout, out_buf, dropped_out),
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
        # Write stdin from a daemon helper thread: the write can block
        # forever against a child that never reads, and it must NOT
        # delay the timed wait below.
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
        # Bounded drain under ONE deadline: normally EOF arrives at
        # once; a stray descendant holding the pipes can only stall
        # the whole drain DRAIN_GRACE_S (threads are daemons — they
        # are abandoned, their captured bytes kept).
        drain_deadline = time.monotonic() + DRAIN_GRACE_S
        for reader in readers:
            remaining = drain_deadline - time.monotonic()
            if remaining > 0:
                reader.join(remaining)
        if timed_out:
            # Reap the killed child so it never lingers as a zombie;
            # ignore this short wait's own expiry.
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
        if timed_out:
            # A timeout is the operationally important outcome: it wins
            # over the strict encoding check.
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
    pipe: IO[bytes], sink: list[bytes], dropped: list[int]
) -> None:
    """Drain a pipe to EOF so the child never blocks on a full pipe.

    Keeps at most STREAM_CAP_BYTES in sink; counts every byte beyond
    the cap in dropped[0]. Runs as a daemon thread: after a kill the
    main thread joins it with a deadline and abandons it if a stray
    descendant keeps the pipe open.
    """
    reader = cast(io.BufferedReader, pipe)  # Popen PIPE is buffered
    kept = 0
    while True:
        # read1 returns whatever is AVAILABLE now (one raw-stream call)
        # instead of blocking for a full 64 KiB: a descendant holding
        # the pipe open must never trap already-arrived bytes inside
        # this call — the main thread abandons the reader after the
        # grace and would otherwise report an EMPTY capture.
        chunk = reader.read1(65536)
        if not chunk:
            return
        if kept < STREAM_CAP_BYTES:
            keep = chunk[: STREAM_CAP_BYTES - kept]
            sink.append(keep)
            # Account by bytes ACTUALLY kept: crediting the whole room
            # here once jumped the counter to the cap, so every later
            # chunk fell through to the else branch (only the first
            # chunk survived) and the dropped count went negative.
            kept += len(keep)
            dropped[0] += len(chunk) - len(keep)
        else:
            dropped[0] += len(chunk)


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the child and its process group (descendants included).

    The child was started with start_new_session=True, so its pid is
    the group id; a plain proc.kill() would orphan grandchildren that
    inherit the pipes and stall the drain until they exit on their own.
    """
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def get_backend() -> Backend:
    """Select the backend for this tool call — the single hook point.

    The factory re-reads TESTBED_PATH on every call (root validation
    happens there: a missing or non-directory TESTBED_PATH is a tool
    error) and constructs a fresh LocalBackend, so the ROOT is never
    cached — only the base commit is, once per root. T23 hooks HERE:
    AGENT_CONTAINER will select the Docker backend.
    """
    return LocalBackend(_testbed_root())


def _testbed_root() -> Path:
    """Read TESTBED_PATH per call; resolve it; never cache."""
    raw = os.environ.get("TESTBED_PATH")
    if not raw:
        raise ToolError("TESTBED_PATH is not set")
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
    """Keep the first OUTPUT_CAP characters; mark what was dropped.

    The marker goes on its own line so a cut mid-line never glues the
    marker onto a partial line of content.
    """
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
    """Record the names a node binds (small stdlib-only lint walker).

    Name nodes with Store (or Del) context cover assignments (plain,
    annotated, augmented), unpacking targets, for/with/comprehension
    targets, and walrus; the remaining binding forms need their own
    node types. Match-statement patterns bind via the name attributes
    of MatchAs and MatchStar and the rest attribute of MatchMapping.
    """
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
    """Map each loaded-but-never-bound name to its first load line.

    Module-file approximation: a name counts as defined when it is
    bound ANYWHERE in the file (any scope) or is a builtin. Both the
    pre-edit and post-edit texts get the same analysis and the
    violations are subtracted, so only edits that introduce a new
    undefined name are reported.
    """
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
    """Read a testbed file, lines numbered cat -n style ("n: line").

    start_line and end_line are 1-based and inclusive; end_line None
    means to the end. Missing or non-UTF-8 files are tool errors; so
    is end_line smaller than start_line, and start_line beyond the
    file's last line (the error names the line count).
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
    """List testbed files: root-relative paths, one per line, sorted.

    Anything under .git is filtered out; pattern is an fnmatch against
    the root-relative path; at most LIST_LIMIT entries are shown, with
    a [truncated N files] marker when more exist.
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
    """Split on the newline character only; strip one trailing CR.

    str.splitlines would also break on form feeds and vertical tabs,
    which would shift line numbers away from Python's own numbering;
    a lone trailing newline does not start a new line.
    """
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


@mcp.tool()
def search_code(pattern: str, file_pattern: str = "*") -> str:
    """Search .py files for a regex; /abs/path.py:N <line> per match.

    The pattern is a Python regular expression searched line by line
    over every .py file in the testbed (skipping .git and build
    artifacts); file_pattern is an fnmatch against the root-relative
    path. Invalid patterns are tool errors; patterns with NESTED
    variable repetition (a variable-count repeat inside another,
    through groups, alternations and lookarounds) are rejected — the
    backtracking engine has no timeout and one such pattern on a long
    line can freeze the server. This is a cheap guard, not a complete
    bound: a pattern without nested repetition but with overlapping
    alternatives inside a repeat can still be slow. Lines longer than
    SEARCH_LINE_CAP are skipped and noted at the end of the output.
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
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid pattern: {exc}") from exc
    backend = get_backend()
    matches: list[tuple[str, int, str]] = []
    skipped = 0
    for display, text in backend.iter_python_files():
        if not fnmatch.fnmatch(backend.relative_of(display), file_pattern):
            continue
        for lineno, line in enumerate(_split_lines(text), start=1):
            if len(line) > SEARCH_LINE_CAP:
                skipped += 1
                continue
            if regex.search(line):
                matches.append((display, lineno, line))
    if not matches:
        out = "No matches found"
        if skipped:
            out += (
                f"\n[{skipped} lines longer than {SEARCH_LINE_CAP} "
                "characters were not searched]"
            )
        return out
    # Enumeration order is backend-specific: sort by display path,
    # then line, so output never depends on it.
    matches.sort(key=lambda m: (m[0], m[1]))
    out = "\n".join(f"{d}:{n} {line}" for d, n, line in matches)
    if skipped:
        out += (
            f"\n[{skipped} lines longer than {SEARCH_LINE_CAP} "
            "characters were not searched]"
        )
    return _cap_output(out)


@mcp.tool()
def search_function_or_class_definition_in_code(name: str) -> str:
    """Find function/class definitions of a name; /abs/path.py:N form.

    Parses every .py file in the testbed (files that fail to parse are
    skipped) and reports every def or class line whose defined name
    equals the argument — nested functions and methods included.
    """
    if not name:
        raise ToolError("name must not be empty")
    backend = get_backend()
    matches: list[tuple[str, int, str]] = []
    for display, text in backend.iter_python_files():
        try:
            tree = _parse(text)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                )
                and node.name == name
            ):
                matches.append(
                    (display, node.lineno, _line_at(text, node.lineno))
                )
    if not matches:
        return "No matches found"
    matches.sort(key=lambda m: (m[0], m[1]))
    return _cap_output("\n".join(f"{d}:{n} {line}" for d, n, line in matches))


@mcp.tool()
def find_references(name: str, filepath: str, line: int) -> str:
    """Find uses of a name; /abs/path.py:N <line> per reference.

    The name is searched as a whole word (regex word boundaries around
    the escaped name) across every .py file in the testbed. Matches in
    the given file at the given 1-based line (the definition site) are
    excluded; escapes of the testbed root are tool errors.
    """
    if not name:
        raise ToolError("name must not be empty")
    if line < 1:
        raise ToolError("line must be 1 or greater")
    backend = get_backend()
    def_display = backend.confine(filepath)
    regex = re.compile(rf"\b{re.escape(name)}\b")
    matches: list[tuple[str, int, str]] = []
    for cand_display, text in backend.iter_python_files():
        for lineno, line_text in enumerate(_split_lines(text), start=1):
            if cand_display == def_display and lineno == line:
                continue
            if regex.search(line_text):
                matches.append((cand_display, lineno, line_text))
    if not matches:
        return "No matches found"
    matches.sort(key=lambda m: (m[0], m[1]))
    return _cap_output("\n".join(f"{d}:{n} {line}" for d, n, line in matches))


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
    """True when a variable-count repeat nests another one.

    A variable-count repeat (minimum different from maximum) that
    contains — through groups, alternations, lookarounds and
    non-capturing groups — another variable-count repeat can explode
    the backtracking engine. Fixed-count repeats are transparent
    containers: exactly-N does not count as a quantifier here.
    """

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


def _cap_section(text: str, limit: int, *, keep_end: bool) -> str:
    """Cap one report section to `limit` characters.

    stdout keeps its FIRST characters; stderr keeps its LAST ones (the
    end of a traceback is what matters). Each carries its own
    [truncated N chars] marker — after the kept text for a head cut,
    on its own line before the kept text for a tail cut.
    """
    if len(text) <= limit:
        return text
    dropped = len(text) - limit
    if keep_end:
        # A tail cut announces the dropped head BEFORE the kept text
        # (the section join already places this on its own line).
        return f"[truncated {dropped} chars]\n{text[-limit:]}"
    return f"{text[:limit]}\n[truncated {dropped} chars]"


@mcp.tool()
def run_tests() -> str:
    """Run the testbed's eval script; report exit code and output tail.

    Runs "bash $EVAL_SCRIPT_PATH" in the testbed root (the path read
    from the environment on every call), no shell, TEST_TIMEOUT_S
    bound. Returns "Exit code: N", a blank line, then the last
    TAIL_CHARS characters of stdout followed by stderr. A timeout is
    a normal observation ("Timed out after N s" plus the partial
    output), not a tool error.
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
    # The markers go AFTER the character cap so they can never be
    # swallowed by it: dropped bytes first, then the abandoned flag.
    return (
        _cap_output(report)
        + _dropped_marker(result.dropped_bytes)
        + (_ABANDONED_MARKER if result.abandoned else "")
    )


@mcp.tool()
def run_command(command: str, workdir: str = ".") -> str:
    """Run a shell command in the testbed; exit code, stdout, stderr.

    workdir is confined to the testbed (relative to it). Returns
    "Exit code: N", a blank line, then STDOUT: and STDERR: sections.
    Each section is capped at half OUTPUT_CAP — stdout keeps its first
    characters, stderr its LAST ones, each with its own truncation
    marker — so a long stdout can never push the error section out;
    the exit-code line and both labels always survive, and the
    not-captured-bytes marker stays last. A timeout is a normal
    observation ("Timed out after N s" plus the partial sections),
    not a tool error.
    """
    if not command:
        raise ToolError("command must not be empty")
    backend = get_backend()
    dir_display = backend.confine(workdir)
    if not backend.is_dir(dir_display):
        raise ToolError(f"not a directory: {dir_display}")
    limit = OUTPUT_CAP // 2

    def _sections(out: str, err: str) -> str:
        # The section CLOSER strips trailing line terminators (CR and
        # LF): CRLF output never leaves a bare \r before STDERR: or
        # at the end of the report.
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
        # The markers go AFTER the section caps so they can never be
        # swallowed by them: dropped bytes first, then the abandoned
        # flag.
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
    """Return the complete testbed diff; untracked files included.

    The patch is the working-tree state relative to the commit HEAD
    pointed to when the backend was FIRST created for this root in
    this process, so the agent's staged or committed work is part of
    it. Runs git in the
    testbed root with NO shell and strict UTF-8 decode: untracked
    files are listed (-z, exclude-standard), PATCH_IGNORE entries
    dropped, the rest intent-to-add (git add -N, --literal-pathspecs,
    chunked), then a pinned diff command (-c core.fileMode=false, -c
    diff.noprefix=false, -c diff.mnemonicPrefix=false, diff
    --no-color --no-ext-diff --no-textconv) against the base commit —
    or without it when the repository has no commits yet — returned
    VERBATIM, never truncated (protocol §5: complete patch or
    explicit error; over PATCH_CAP is a tool error naming the size
    and the cap). A clean tree returns "No changes detected"; a git
    failure, a hung git command, or a non-UTF-8 patch is a tool
    error. Limits: binary files are not representable in the text
    diff, and the intent-to-add step leaves entries in the index (a
    later call is unaffected; truly concurrent calls can collide on
    the index lock).
    """
    backend = get_backend()
    if not backend.is_repo_top_level():
        # Nothing outside the testbed may ever be written: git would
        # otherwise act on the OUTER repository's index and history.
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
        # --literal-pathspecs (global option, before the subcommand):
        # names with glob metacharacters are taken literally, never
        # read as a pathspec pattern.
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
        # No commits yet: diff against the EMPTY TREE (hash-object
        # works for any hash algorithm), so even STAGED files appear.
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
    """Replace every occurrence of old_str in a testbed file.

    The edit is written to disk BEFORE the checks, so the feedback
    describes what the edit introduced: first a "Replaced N
    occurrence(s)" line, then — for .py files only — "syntax OK" or a
    "SYNTAX ERROR introduced: <message> (line L) — fix it" line, then
    one "LINT VIOLATION: undefined name 'x' (line L)" line per NEWLY
    undefined name (undefined in the edited text but not in the
    pre-edit text; all violations when the pre-edit text does not
    parse; the lint is skipped entirely when the file has a star
    import). Zero matches, an empty old_str, and missing files are
    tool errors. The report goes through the output cap.
    """
    if not old_str:
        raise ToolError("old_str must not be empty")
    backend = get_backend()
    display = backend.confine(filepath)
    pre_text = backend.read_text(display)
    original_old_str = old_str
    count = pre_text.count(old_str)
    # A consistently-CRLF file (every line feed preceded by a carriage
    # return) converts BARE line feeds in old_str/new_str — always,
    # not only when matching fails — so even a single-line old_str
    # with a multi-line new_str keeps CRLF endings. The lookbehind
    # never touches a line feed that already has a carriage return,
    # so text already containing CRLF is never double-converted.
    consistently_crlf = "\n" in pre_text and pre_text.count(
        "\n"
    ) == pre_text.count("\r\n")
    if consistently_crlf and "\n" in old_str + new_str:
        bare_lf = re.compile(r"(?<!\r)\n")
        old_str = bare_lf.sub("\r\n", old_str)
        new_str = bare_lf.sub("\r\n", new_str)
        count = pre_text.count(old_str)
    if count == 0:
        # Quote the ORIGINAL argument: on a consistently-CRLF file the
        # matching forms are converted, but the caller typed LF forms.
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
