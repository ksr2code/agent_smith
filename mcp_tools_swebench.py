"""SWE-bench MCP tools, local mode (T10).

The nine SWE-bench tools are thin: matching, formatting, and output
caps live host-side in this module, while ALL file and process access
goes through one I/O backend object (LocalBackend here; a Docker
backend selected by AGENT_CONTAINER arrives with T23 and must
reproduce the same operation contract, so outputs stay byte-identical
across modes — ADR-0009).

Every path is confined under TESTBED_PATH, which is read from the
environment on every tool call (never cached, never hardcoded) and
resolved; a resolved path must equal the root or have the root among
its parents, so symlinks and dot-dot escapes are denied with a tool
error. Tool errors raise ToolError (FastMCP marks the call isError).

This leg implements the seam plus read_file and list_files; the
remaining tools build on it in later commits.
"""

import ast
import builtins
import fnmatch
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

from mcp.server.fastmcp.exceptions import ToolError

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


class LocalBackend:
    """File/process access to the testbed (local mode).

    Operation contract — the Docker backend (T23) must reproduce it
    exactly so tool outputs stay byte-identical across modes:

    - read_text(path) -> str: file content decoded as UTF-8. A decode
      failure or OS-level read failure is a ToolError.
    - write_text(path, text) -> None: writes text as UTF-8. An OS-level
      failure is a ToolError.
    - list_files(directory, pattern) -> list[str]: every file under
      directory as a root-relative display path (forward slashes),
      sorted, with anything under a .git directory filtered out and
      fnmatch applied to the root-relative path.
    - iter_python_files() -> Iterator[tuple[str, str]]: pairs of
      (absolute display path, text) for every .py file under the root,
      skipping the .git directory, PATCH_IGNORE entries, and files
      that do not decode as UTF-8 (search must stay robust; read_file
      still errors explicitly when asked for a bad file directly).
    - run(argv, workdir, stdin, timeout) -> (exit code, stdout,
      stderr): runs argv with NO shell, stdin as text (None = closed),
      the filtered child environment (no *API_KEY* variables), bounded
      by timeout; a timeout is a ToolError.
    - run_shell(command, workdir, timeout) -> same return shape: the
      only shell case (sh -c style), for run_tests and run_command.

    Paths are absolute testbed paths; the root is fixed at
    construction time (the selection function re-reads TESTBED_PATH on
    every call, so nothing survives across calls).
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def read_text(self, path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(
                f"cannot decode {path.as_posix()} as UTF-8: {exc}"
            ) from exc
        except OSError as exc:
            raise ToolError(f"cannot read {path.as_posix()}: {exc}") from exc

    def write_text(self, path: Path, text: str) -> None:
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as exc:
            raise ToolError(f"cannot write {path.as_posix()}: {exc}") from exc

    def list_files(self, directory: Path, pattern: str) -> list[str]:
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(
            directory, followlinks=False
        ):
            dirnames[:] = sorted(
                d for d in dirnames if d != ".git" and not _dir_pruned(d)
            )
            for name in sorted(filenames):
                rel = (Path(dirpath) / name).relative_to(self.root).as_posix()
                if fnmatch.fnmatch(rel, pattern):
                    matches.append(rel)
        return sorted(matches)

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
                if _file_ignored(full.relative_to(self.root).as_posix()):
                    continue
                try:
                    text = full.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                yield full.as_posix(), text

    def run(
        self,
        argv: list[str],
        workdir: Path,
        stdin: str | None,
        timeout: float,
    ) -> tuple[int, str, str]:
        try:
            proc = subprocess.run(
                argv,
                cwd=workdir,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                shell=False,
                env=_child_env(),
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(
                f"command timed out after {timeout:g} s: {argv[0]}"
            ) from exc
        except OSError as exc:
            raise ToolError(f"cannot run {argv[0]}: {exc}") from exc
        return proc.returncode, proc.stdout, proc.stderr

    def run_shell(
        self,
        command: str,
        workdir: Path,
        timeout: float,
    ) -> tuple[int, str, str]:
        try:
            proc = subprocess.run(
                command,
                cwd=workdir,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env=_child_env(),
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(
                f"command timed out after {timeout:g} s: {command}"
            ) from exc
        except OSError as exc:
            raise ToolError(f"cannot run command: {exc}") from exc
        return proc.returncode, proc.stdout, proc.stderr


def get_backend() -> LocalBackend:
    """Return the I/O backend for this tool call.

    The testbed root is re-read from TESTBED_PATH on every call (never
    cached). T23 hooks here: AGENT_CONTAINER will select the Docker
    backend instead.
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


def _confine(root: Path, raw: str) -> tuple[Path, str]:
    """Normalize then confine a path under the testbed root.

    Returns (resolved absolute path, display path). The resolved path
    must equal the root or have the root among its parents, so
    symlinks and dot-dot escapes are denied with a tool error.
    """
    resolved_root = root.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = resolved_root / candidate
    resolved = candidate.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ToolError(f"path escapes the testbed root: {raw}")
    return resolved, resolved.as_posix()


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
        key: value for key, value in os.environ.items() if "API_KEY" not in key
    }


_BUILTIN_NAMES = frozenset(dir(builtins))


def _collect_bound(node: ast.AST, bound: set[str]) -> None:
    """Record the names a node binds (small stdlib-only lint walker).

    Name nodes with Store (or Del) context cover assignments (plain,
    annotated, augmented), unpacking targets, for/with/comprehension
    targets, and walrus; the remaining binding forms need their own
    node types. Match-statement patterns bind without Name nodes and
    are out of scope for this walker (may miss a match binding).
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
    elif isinstance(node, ast.ExceptHandler):
        if node.name:
            bound.add(node.name)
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
    tree = ast.parse(text)
    for node in ast.walk(tree):
        _collect_bound(node, bound)
        _collect_load(node, loaded)
    return {
        name: line
        for name, line in sorted(loaded.items(), key=lambda kv: kv[1])
        if name not in bound and name not in _BUILTIN_NAMES
    }


def read_file(
    filepath: str, start_line: int = 1, end_line: int | None = None
) -> str:
    """Read a testbed file, lines numbered cat -n style ("n: line").

    start_line and end_line are 1-based and inclusive; end_line None
    means to the end. Missing or non-UTF-8 files are tool errors.
    """
    if start_line < 1:
        raise ToolError("start_line must be 1 or greater")
    backend = get_backend()
    path, _ = _confine(backend.root, filepath)
    text = backend.read_text(path)
    lines = text.splitlines()
    selected = lines[start_line - 1 : end_line]
    numbered = [
        f"{n}: {line}" for n, line in enumerate(selected, start=start_line)
    ]
    return _cap_output("\n".join(numbered))


def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List testbed files: root-relative paths, one per line, sorted.

    Anything under .git is filtered out; pattern is an fnmatch against
    the root-relative path; at most LIST_LIMIT entries are shown, with
    a [truncated N files] marker when more exist.
    """
    backend = get_backend()
    dir_path, _ = _confine(backend.root, directory)
    if not dir_path.is_dir():
        raise ToolError(f"not a directory: {dir_path.as_posix()}")
    rel_paths = backend.list_files(dir_path, pattern)
    out = "\n".join(rel_paths[:LIST_LIMIT])
    if len(rel_paths) > LIST_LIMIT:
        out += f"\n[truncated {len(rel_paths) - LIST_LIMIT} files]"
    return out


def edit_file(filepath: str, old_str: str, new_str: str) -> str:
    """Replace every occurrence of old_str in a testbed file.

    The edit is written to disk BEFORE the checks, so the feedback
    describes what the edit introduced: first a "Replaced N
    occurrence(s)" line, then "syntax OK" or a "SYNTAX ERROR
    introduced: <message> (line L) — fix it" line, then one
    "LINT VIOLATION: undefined name 'x' (line L)" line per NEWLY
    undefined name (undefined in the edited text but not in the
    pre-edit text; all violations when the pre-edit text does not
    parse). Zero matches and missing files are tool errors.
    """
    backend = get_backend()
    path, _ = _confine(backend.root, filepath)
    pre_text = backend.read_text(path)
    count = pre_text.count(old_str)
    if count == 0:
        raise ToolError(f"old_str not found: {old_str[:200]!r}")
    new_text = pre_text.replace(old_str, new_str)
    backend.write_text(path, new_text)
    report = [f"Replaced {count} occurrence(s)"]
    try:
        ast.parse(new_text)
    except SyntaxError as exc:
        line = exc.lineno or 0
        report.append(
            f"SYNTAX ERROR introduced: {exc.msg} (line {line}) — fix it"
        )
        return "\n".join(report)
    report.append("syntax OK")
    pre_violations: dict[str, int] | None
    try:
        pre_violations = _undefined_names(pre_text)
    except SyntaxError:
        pre_violations = None
    for name, line in _undefined_names(new_text).items():
        if pre_violations is not None and name in pre_violations:
            continue
        report.append(f"LINT VIOLATION: undefined name '{name}' (line {line})")
    return "\n".join(report)
