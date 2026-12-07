"""SWE-bench MCP tools (T10) — the FastMCP server "swebench-tools".

The nine tools are thin: matching, formatting, and output caps live
host-side in this module, while ALL file and process access goes
through one I/O backend object (LocalBackend here; a Docker backend
selected by AGENT_CONTAINER arrives with T23 and must reproduce the
same operation contract, so outputs stay byte-identical across modes
— ADR-0009).

Every path is confined under TESTBED_PATH, which is read from the
environment on every tool call (never cached, never hardcoded) and
resolved; a resolved path must equal the root or have the root among
its parents, so symlinks and dot-dot escapes are denied with a tool
error. Tool errors raise ToolError (FastMCP marks the call isError).
Child commands never receive environment variables whose name
contains API_KEY; a child-command timeout is a CommandTimeout
carrying the partial output, and the tool layer shapes the returned
observation.

The tools: read_file (cat -n style), edit_file (replace + syntax and
lint feedback), list_files, search_code, and
search_function_or_class_definition_in_code, find_references (the
search trio, /abs/path.py:N <line> per match), run_tests (the eval
script), get_patch (complete testbed diff), run_command.

Transports: stdio is the default — running this module serves it;
the single argument "http" serves streamable HTTP instead. Both
transports expose the same tool surface, and the functions stay
plainly importable for direct testing.
"""

import ast
import builtins
import fnmatch
import os
import re
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from mcp.server.fastmcp import FastMCP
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
PATCH_ADD_CHUNK = 100  # git add -N argv chunk size (very many paths)

mcp = FastMCP("swebench-tools")


class CommandTimeout(Exception):
    """A child command exceeded its timeout — NOT a tool error.

    Carries the stdout and stderr drained from the child's pipes after
    it was killed (strings, possibly empty). Raised by the backend;
    the TOOL layer decides the shape of the returned observation
    (protocol §5: only service or configuration failures are tool
    errors).
    """

    def __init__(self, stdout: str, stderr: str) -> None:
        super().__init__("command timed out")
        self.stdout = stdout
        self.stderr = stderr


class LocalBackend:
    """File/process access to the testbed (local mode).

    Operation contract — the Docker backend (T23) must reproduce it
    exactly so tool outputs stay byte-identical across modes:

    - read_text(path) -> str: file content decoded as UTF-8, with
      line endings preserved byte-for-byte (opened with newline="",
      so CRLF files survive edits unchanged). A decode failure or
      OS-level read failure is a ToolError.
    - write_text(path, text) -> None: writes text as UTF-8, no line
      ending translation (newline=""). An OS-level failure is a
      ToolError.
    - list_files(directory, pattern) -> list[str]: every file under
      directory as a root-relative display path (forward slashes),
      sorted, with anything under a .git directory filtered out and
      fnmatch applied to the root-relative path (PATCH_IGNORE does
      NOT scope the listing; it scopes searches and patches).
    - iter_python_files() -> Iterator[tuple[str, str]]: pairs of
      (absolute display path, text) for every .py file under the root,
      skipping the .git directory, PATCH_IGNORE entries, and files
      that do not decode as UTF-8 (search must stay robust; read_file
      still errors explicitly when asked for a bad file directly).
    - run(argv, workdir, stdin, timeout) -> (exit code, stdout,
      stderr): runs argv with NO shell, stdin as text (None = closed
      at once), the filtered child environment (no *API_KEY*
      variables), bounded by timeout. The child starts its own process
      group, so a timeout kills the WHOLE tree: the child is killed,
      the pipes are drained, and CommandTimeout is raised carrying the
      partial output — a timeout is an observation for the tool layer
      to shape, NOT a tool error. OS-level spawn failures (cannot run)
      are ToolError.
    - run_shell(command, workdir, timeout) -> same return shape and
      timeout semantics: the only shell case (sh -c style), for
      run_tests and run_command.

    Paths are absolute testbed paths; the root is fixed at
    construction time (the selection function re-reads TESTBED_PATH on
    every call, so nothing survives across calls).
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def read_text(self, path: Path) -> str:
        try:
            with open(path, "r", encoding="utf-8", newline="") as fh:
                return fh.read()
        except UnicodeDecodeError as exc:
            raise ToolError(
                f"cannot decode {path.as_posix()} as UTF-8: {exc}"
            ) from exc
        except OSError as exc:
            raise ToolError(f"cannot read {path.as_posix()}: {exc}") from exc

    def write_text(self, path: Path, text: str) -> None:
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        except OSError as exc:
            raise ToolError(f"cannot write {path.as_posix()}: {exc}") from exc

    def list_files(self, directory: Path, pattern: str) -> list[str]:
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(
            directory, followlinks=False
        ):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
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
            proc = subprocess.Popen(
                argv,
                cwd=workdir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=False,
                start_new_session=True,
                env=_child_env(),
            )
        except OSError as exc:
            raise ToolError(f"cannot run {argv[0]}: {exc}") from exc
        return _finish(proc, stdin, timeout)

    def run_shell(
        self,
        command: str,
        workdir: Path,
        timeout: float,
    ) -> tuple[int, str, str]:
        try:
            proc = subprocess.Popen(
                command,
                cwd=workdir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=True,
                start_new_session=True,
                env=_child_env(),
            )
        except OSError as exc:
            raise ToolError(f"cannot run command: {exc}") from exc
        return _finish(proc, None, timeout)


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill the child and its process group (descendants included).

    The child was started with start_new_session=True, so its pid is
    the group id; a plain proc.kill() would orphan grandchildren that
    inherit the pipes and stall the drain until they exit on their own.
    """
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _finish(
    proc: subprocess.Popen[str], stdin: str | None, timeout: float
) -> tuple[int, str, str]:
    """Wait for the child; on expiry kill it, drain, raise CommandTimeout.

    The drained output after the kill includes anything the child
    produced before expiry, so partial output is captured reliably.
    """
    try:
        out, err = proc.communicate(input=stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        out, err = proc.communicate()
        raise CommandTimeout(out or "", err or "") from None
    return proc.returncode, out, err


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
_MODULE_DUNDERS = frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__loader__",
        "__spec__",
        "__builtins__",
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
    tree = ast.parse(text)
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
    for node in ast.walk(ast.parse(text)):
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
    path, _ = _confine(backend.root, filepath)
    text = backend.read_text(path)
    lines = text.splitlines()
    if start_line > len(lines):
        raise ToolError(
            f"start_line {start_line} is beyond the last line: "
            f"{path.as_posix()} has {len(lines)} lines"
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
    dir_path, _ = _confine(backend.root, directory)
    if not dir_path.is_dir():
        raise ToolError(f"not a directory: {dir_path.as_posix()}")
    rel_paths = backend.list_files(dir_path, pattern)
    out = "\n".join(rel_paths[:LIST_LIMIT])
    if len(rel_paths) > LIST_LIMIT:
        out += f"\n[truncated {len(rel_paths) - LIST_LIMIT} files]"
    return _cap_output(out)


def _relative_of(root: Path, display: str) -> str:
    """Root-relative form of a display path.

    Host-side helper: a Docker backend's tool layer reuses it to
    derive the relative path from whatever display path its candidates
    carry, so file_pattern matching stays byte-identical across modes.
    """
    prefix = root.as_posix().rstrip("/") + "/"
    if display.startswith(prefix):
        return display[len(prefix) :]
    return display


def _line_at(text: str, lineno: int) -> str:
    """The 1-based line's text with its terminator stripped."""
    lines = text.splitlines()
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1]
    return ""


@mcp.tool()
def search_code(pattern: str, file_pattern: str = "*") -> str:
    """Search .py files for a regex; /abs/path.py:N <line> per match.

    The pattern is a Python regular expression searched line by line
    over every .py file in the testbed (skipping .git and build
    artifacts); file_pattern is an fnmatch against the root-relative
    path. Invalid patterns are tool errors.
    """
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid pattern: {exc}") from exc
    backend = get_backend()
    out: list[str] = []
    for display, text in backend.iter_python_files():
        if not fnmatch.fnmatch(
            _relative_of(backend.root, display), file_pattern
        ):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                out.append(f"{display}:{lineno} {line}")
    if not out:
        return "No matches found"
    return _cap_output("\n".join(out))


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
    out: list[str] = []
    for display, text in backend.iter_python_files():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                )
                and node.name == name
            ):
                out.append(
                    f"{display}:{node.lineno} {_line_at(text, node.lineno)}"
                )
    if not out:
        return "No matches found"
    return _cap_output("\n".join(out))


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
    backend = get_backend()
    _, display = _confine(backend.root, filepath)
    regex = re.compile(rf"\b{re.escape(name)}\b")
    out: list[str] = []
    for cand_display, text in backend.iter_python_files():
        for lineno, line_text in enumerate(text.splitlines(), start=1):
            if cand_display == display and lineno == line:
                continue
            if regex.search(line_text):
                out.append(f"{cand_display}:{lineno} {line_text}")
    if not out:
        return "No matches found"
    return _cap_output("\n".join(out))


def _tail(text: str) -> str:
    """The last TAIL_CHARS characters of an output stream."""
    return text[-TAIL_CHARS:]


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
        code, out, err = backend.run(
            ["bash", raw], backend.root, None, TEST_TIMEOUT_S
        )
    except CommandTimeout as exc:
        head = f"Timed out after {TEST_TIMEOUT_S:g} s"
        return _cap_output(f"{head}\n\n{_tail(exc.stdout + exc.stderr)}")
    return f"Exit code: {code}\n\n{_tail(out + err)}"


@mcp.tool()
def run_command(command: str, workdir: str = ".") -> str:
    """Run a shell command in the testbed; exit code, stdout, stderr.

    workdir is confined to the testbed (relative to it). Returns
    "Exit code: N", a blank line, then STDOUT: and STDERR: sections;
    the whole report goes through the output cap. A timeout is a
    normal observation ("Timed out after N s" plus the partial
    sections), not a tool error.
    """
    if not command:
        raise ToolError("command must not be empty")
    backend = get_backend()
    dir_path, _ = _confine(backend.root, workdir)
    if not dir_path.is_dir():
        raise ToolError(f"not a directory: {dir_path.as_posix()}")

    def _sections(out: str, err: str) -> str:
        return (
            f"STDOUT:\n{out.rstrip(chr(10))}\n\nSTDERR:\n{err.rstrip(chr(10))}"
        )

    try:
        code, out, err = backend.run_shell(
            command, dir_path, COMMAND_TIMEOUT_S
        )
    except CommandTimeout as exc:
        head = f"Timed out after {COMMAND_TIMEOUT_S:g} s"
        return _cap_output(f"{head}\n\n{_sections(exc.stdout, exc.stderr)}")
    return _cap_output(f"Exit code: {code}\n\n{_sections(out, err)}")


@mcp.tool()
def get_patch() -> str:
    """Return the complete testbed diff; untracked files included.

    Runs git in the testbed root with NO shell: untracked files are
    listed (-z, exclude-standard), PATCH_IGNORE entries dropped, the
    rest intent-to-add (git add -N, chunked), then
    "git -c core.fileMode=false diff" returned VERBATIM — never
    truncated (protocol §5: complete patch or explicit error; over
    PATCH_CAP is a tool error naming the size and the cap). A clean
    tree returns "No changes detected"; a git failure or a hung git
    command is a tool error (the latter carrying the timeout).
    """
    backend = get_backend()
    root = backend.root

    def _git(argv: list[str]) -> str:
        try:
            code, out, err = backend.run(argv, root, None, COMMAND_TIMEOUT_S)
        except CommandTimeout as exc:
            raise ToolError(
                f"git timed out after {COMMAND_TIMEOUT_S:g} s"
            ) from exc
        if code != 0:
            raise ToolError(f"git failed: {_tail(err)}")
        return out

    listed = _git(["git", "ls-files", "--others", "--exclude-standard", "-z"])
    kept = [p for p in listed.split("\x00") if p and not _file_ignored(p)]
    for start in range(0, len(kept), PATCH_ADD_CHUNK):
        chunk = kept[start : start + PATCH_ADD_CHUNK]
        # --literal-pathspecs (global option, before the subcommand):
        # names with glob metacharacters are taken literally, never
        # read as a pathspec pattern.
        _git(["git", "--literal-pathspecs", "add", "-N", "--"] + chunk)
    diff = _git(["git", "-c", "core.fileMode=false", "diff"])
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
    path, _ = _confine(backend.root, filepath)
    pre_text = backend.read_text(path)
    count = pre_text.count(old_str)
    if count == 0:
        raise ToolError(f"old_str not found: {old_str[:200]!r}")
    new_text = pre_text.replace(old_str, new_str)
    backend.write_text(path, new_text)
    report = [f"Replaced {count} occurrence(s)"]
    if not path.name.endswith(".py"):
        return _cap_output("\n".join(report))
    try:
        ast.parse(new_text)
    except SyntaxError as exc:
        line = exc.lineno or 0
        report.append(
            f"SYNTAX ERROR introduced: {exc.msg} (line {line}) — fix it"
        )
        return _cap_output("\n".join(report))
    report.append("syntax OK")
    if _has_star_import(new_text):
        return _cap_output("\n".join(report))
    pre_violations: dict[str, int] | None
    try:
        pre_violations = _undefined_names(pre_text)
    except SyntaxError:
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
