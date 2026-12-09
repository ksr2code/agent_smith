"""Tests for mcp_tools_swebench (T10): the I/O backend seam,
TESTBED_PATH confinement, and all nine tools — read_file (cat -n
style lines), edit_file (replace + syntax/lint feedback), list_files,
the search trio (search_code,
search_function_or_class_definition_in_code, find_references), the
process pair (run_tests on EVAL_SCRIPT_PATH, run_command), and
get_patch (complete testbed diff).

The tools are called directly as plain functions; the FastMCP wiring
is exercised separately (tests/test_swebench_server.py, stdio and
streamable HTTP smoke).
"""

import os
import posixpath
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import mcp_tools_swebench as sweb
from mcp_tools_swebench import (
    edit_file,
    find_references,
    get_patch,
    list_files,
    read_file,
    run_command,
    run_tests,
    search_code,
    search_function_or_class_definition_in_code,
)


def _ten_lines(testbed: Path) -> None:
    (testbed / "ten.py").write_text(
        "\n".join(f"line{i}" for i in range(1, 11)) + "\n", encoding="utf-8"
    )


@pytest.fixture()
def testbed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small testbed: nested .py files, a .git dir, TESTBED_PATH set."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "core.py").write_text(
        "def run():\n    return 1\n", encoding="utf-8"
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "tool.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    monkeypatch.setenv("TESTBED_PATH", str(tmp_path))
    return tmp_path


@pytest.fixture()
def git_testbed(testbed: Path) -> Path:
    """The testbed as a REAL git repository: init, config, one commit."""
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "Test"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "add", "-A"],
        ["git", "commit", "--quiet", "-m", "init"],
    ):
        proc = subprocess.run(
            argv, cwd=testbed, capture_output=True, check=False
        )
        assert proc.returncode == 0, proc.stderr
    return testbed


# --- confinement -------------------------------------------------------


def test_unset_testbed_path_denied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: starting without TESTBED_PATH or caching a root.
    monkeypatch.delenv("TESTBED_PATH", raising=False)
    with pytest.raises(ToolError, match="TESTBED_PATH"):
        read_file("pkg/core.py")


def test_read_inside_root_relative_and_absolute(testbed: Path) -> None:
    # Catches: rejecting relative paths or absolutizing wrongly.
    expected = "1: def run():\n2:     return 1"
    assert read_file("pkg/core.py") == expected
    assert read_file(str(testbed / "pkg" / "core.py")) == expected


def test_benign_dotdot_normalized(testbed: Path) -> None:
    # Catches: rejecting any '..' instead of normalizing it.
    expected = "1: def run():\n2:     return 1"
    assert read_file("pkg/../pkg/core.py") == expected


def test_dotdot_escape_denied(testbed: Path) -> None:
    # Catches: confinement without the resolve-then-parents check.
    outside = testbed.parent / "outside_dotdot.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    with pytest.raises(ToolError, match="escapes"):
        read_file("../outside_dotdot.py")


def test_absolute_outside_denied(testbed: Path) -> None:
    # Catches: confinement that only guards relative paths.
    outside = testbed.parent / "outside_abs.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    with pytest.raises(ToolError, match="escapes"):
        read_file(str(outside))


def test_symlink_escape_denied(testbed: Path) -> None:
    # Catches: checking the raw path, not the resolved target.
    outside_dir = testbed.parent / "sweb_outside"
    outside_dir.mkdir(exist_ok=True)
    secret = outside_dir / "secret.py"
    secret.write_text("secret = 1\n", encoding="utf-8")
    link = testbed / "link.py"
    link.symlink_to(secret)
    with pytest.raises(ToolError, match="escapes"):
        read_file("link.py")


def test_testbed_path_not_cached(
    testbed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a root read once at startup and cached across calls.
    assert read_file("pkg/core.py").startswith("1: def run():")
    other = tmp_path / "other_root"
    other.mkdir()
    (other / "solo.py").write_text("y = 2\n", encoding="utf-8")
    monkeypatch.setenv("TESTBED_PATH", str(other))
    assert read_file("solo.py") == "1: y = 2"
    # The old root's files are no longer visible: the relative path
    # resolves against the NEW root (missing-file error, not old
    # content) — nothing about TESTBED_PATH is cached.
    with pytest.raises(ToolError):
        read_file("pkg/core.py")


# --- read_file ---------------------------------------------------------


def test_read_file_numbers_lines_cat_n_style(testbed: Path) -> None:
    # Catches: off-by-one numbering or a wrong 'n: line' separator.
    assert read_file("pkg/core.py") == "1: def run():\n2:     return 1"


def test_read_file_line_ranges(testbed: Path) -> None:
    # Catches: exclusive or zero-based range slicing.
    _ten_lines(testbed)
    assert read_file("ten.py", 2, 4) == "2: line2\n3: line3\n4: line4"
    assert read_file("ten.py", 9) == "9: line9\n10: line10"
    assert read_file("ten.py", 1, 1) == "1: line1"
    assert read_file("ten.py", 10) == "10: line10"


def test_read_file_missing_file_raises(testbed: Path) -> None:
    # Catches: missing files returning empty output instead of a tool error.
    with pytest.raises(ToolError):
        read_file("nope.py")


def test_read_file_non_utf8_raises(testbed: Path) -> None:
    # Catches: silent byte-loss decoding of non-UTF-8 files.
    (testbed / "bin.dat").write_bytes(b"\xff\xfe\x00binary")
    with pytest.raises(ToolError):
        read_file("bin.dat")


def test_output_cap_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unbounded read_file or a wrong dropped-count marker.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 5)
    full = "1: def run():\n2:     return 1"
    expected = full[:5] + f"\n[truncated {len(full) - 5} chars]"
    assert read_file("pkg/core.py") == expected


# --- list_files --------------------------------------------------------


def test_list_files_relative_sorted_git_filtered(testbed: Path) -> None:
    # Catches: absolute or unordered listings, or .git leaking into them.
    assert list_files().splitlines() == [
        "README.md",
        "pkg/__init__.py",
        "pkg/core.py",
        "scripts/tool.py",
    ]


def test_list_files_nested_git_and_pattern(testbed: Path) -> None:
    # Catches: matching bare names, not root-relative paths.
    nested_git = testbed / "pkg" / ".git"
    nested_git.mkdir()
    (nested_git / "config").write_text("x\n", encoding="utf-8")
    (testbed / "pkg" / "extra.py").write_text("e = 1\n", encoding="utf-8")
    assert list_files(pattern="*.py").splitlines() == [
        "pkg/__init__.py",
        "pkg/core.py",
        "pkg/extra.py",
        "scripts/tool.py",
    ]
    # The pattern matches against the ROOT-relative path, so scoping
    # by directory does not strip the prefix from the pattern match.
    assert list_files(directory="pkg", pattern="*.py").splitlines() == [
        "pkg/__init__.py",
        "pkg/core.py",
        "pkg/extra.py",
    ]
    assert list_files().splitlines() == [
        "README.md",
        "pkg/__init__.py",
        "pkg/core.py",
        "pkg/extra.py",
        "scripts/tool.py",
    ]


def test_list_files_limit_and_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a missing LIST_LIMIT cut or a wrong files marker.
    monkeypatch.setattr(sweb, "LIST_LIMIT", 3)
    out = list_files()
    lines = out.splitlines()
    assert lines[:3] == ["README.md", "pkg/__init__.py", "pkg/core.py"]
    assert lines[3] == "[truncated 1 file]"


def test_list_files_directory_outside_root_denied(testbed: Path) -> None:
    # Catches: the directory argument bypassing confinement.
    with pytest.raises(ToolError, match="escapes"):
        list_files(directory=str(testbed.parent))


def test_list_files_missing_directory_raises(testbed: Path) -> None:
    # Catches: missing directories returning an empty listing.
    with pytest.raises(ToolError):
        list_files(directory="missing_dir")


# --- I/O backend seam (operation contract for T23) ---------------------


def test_get_backend_is_local(testbed: Path) -> None:
    # Catches: the wrong backend, or skipped root validation.
    backend = sweb.get_backend()
    assert isinstance(backend, sweb.LocalBackend)
    assert backend.root == testbed.resolve()


def test_backend_write_read_roundtrip(testbed: Path) -> None:
    # Catches: write/read asymmetry (lost text or encoding drift).
    backend = sweb.get_backend()
    target = (testbed / "new.txt").as_posix()
    backend.write_text(target, "a\nb\n")
    assert backend.read_text(target) == "a\nb\n"


def test_backend_run_no_shell_stdin_exit(testbed: Path) -> None:
    # Catches: shell-joined argv, lost stdin, or a mangled exit code.
    backend = sweb.get_backend()
    workdir = str(testbed)
    result = backend.run(
        [sys.executable, "-c", "print('hi')"], workdir, None, 10.0
    )
    assert (result.exit_code, result.stdout.strip(), result.stderr) == (
        0,
        "hi",
        "",
    )
    result = backend.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('bad'); sys.exit(3)",
        ],
        workdir,
        None,
        10.0,
    )
    assert (result.exit_code, result.stdout, result.stderr) == (3, "", "bad")
    result = backend.run(
        [sys.executable, "-c", "import sys; print(sys.stdin.read())"],
        workdir,
        "ping",
        10.0,
    )
    assert (result.exit_code, result.stdout.strip()) == (0, "ping")
    # "echo hi" as ONE argv entry must fail: no shell joins it.
    with pytest.raises(ToolError):
        backend.run(["echo hi"], workdir, None, 10.0)


def test_backend_run_timeout_raises_command_timeout(
    testbed: Path,
) -> None:
    # Catches: a timeout raised as ToolError or losing the partial output.
    backend = sweb.get_backend()
    with pytest.raises(sweb.CommandTimeout) as excinfo:
        backend.run(
            [
                sys.executable,
                "-c",
                # Block-buffered to a pipe: without flush=True the
                # line would sit in the child's buffer at kill time.
                "print('partial', flush=True); import time; time.sleep(5)",
            ],
            testbed,
            None,
            1.0,
        )
    # A timeout is NOT a tool error: it carries the partial output and
    # the tool layer decides the observation shape.
    assert excinfo.value.stdout == "partial\n"
    assert excinfo.value.stderr == ""
    assert not isinstance(excinfo.value, ToolError)


def test_backend_run_shell_timeout_carries_partial(testbed: Path) -> None:
    # Catches: the shell path missing the bounded drain.
    backend = sweb.get_backend()
    with pytest.raises(sweb.CommandTimeout) as excinfo:
        backend.run_shell("printf 'to stdout'; sleep 5", str(testbed), 1.0)
    assert "to stdout" in excinfo.value.stdout


def test_backend_run_timeout_kills_descendants(testbed: Path) -> None:
    # Catches: killing only the leader (orphans stall the drain).
    backend = sweb.get_backend()
    script = testbed / "slow.sh"
    script.write_text("echo before; sleep 30\n", encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(sweb.CommandTimeout):
        # A script file makes bash fork for sleep 30 (no -c exec
        # optimization): the child inherits the pipes, so without a
        # process-group kill the drain waits for the orphan.
        backend.run(["bash", str(script)], str(testbed), None, 1.0)
    elapsed = time.monotonic() - started
    assert elapsed < 15, f"timeout drain took {elapsed:.1f} s"


def test_backend_run_shell(testbed: Path) -> None:
    # Catches: run_shell quoting its command into argv form.
    backend = sweb.get_backend()
    result = backend.run_shell("printf 'a\\nb'", str(testbed), 10.0)
    assert (result.exit_code, result.stdout, result.stderr) == (0, "a\nb", "")


def test_iter_python_files_skips_git_and_artifacts(testbed: Path) -> None:
    # Catches: .git, artifacts, or bad bytes in the search scope.
    (testbed / "build").mkdir()
    (testbed / "build" / "gen.py").write_text("z = 1\n", encoding="utf-8")
    (testbed / "__pycache__").mkdir()
    (testbed / "__pycache__" / "c.py").write_text("q = 1\n", encoding="utf-8")
    (testbed / ".git" / "hook.py").write_text("h = 1\n", encoding="utf-8")
    (testbed / "weird.py").write_bytes(b"\xff not utf8")
    backend = sweb.get_backend()
    found = dict(backend.iter_python_files())
    assert set(found) == {
        (testbed / "pkg" / "__init__.py").as_posix(),
        (testbed / "pkg" / "core.py").as_posix(),
        (testbed / "scripts" / "tool.py").as_posix(),
    }


def test_child_env_drops_api_key_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: forwarding *API_KEY* variables to child processes.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("MY_API_KEY_2", "x")
    env = sweb._child_env()
    assert "OPENAI_API_KEY" not in env
    assert "MY_API_KEY_2" not in env
    assert "PATH" in env


# --- edit_file ---------------------------------------------------------


def test_edit_file_replaces_all_and_syntax_ok(testbed: Path) -> None:
    # Catches: replace-first-only, a wrong count, or an unedited file on disk.
    (testbed / "app.py").write_text("a = OLD\nb = OLD\n", encoding="utf-8")
    out = edit_file("app.py", "OLD", "NEW")
    lines = out.splitlines()
    assert lines[0] == "Replaced 2 occurrence(s)"
    assert lines[1] == "syntax OK"
    assert (testbed / "app.py").read_text(encoding="utf-8") == (
        "a = NEW\nb = NEW\n"
    )


def test_edit_file_zero_matches_raises_quoting_old_str(
    testbed: Path,
) -> None:
    # Catches: silent no-op edits or an unbounded old_str quote.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        edit_file("app.py", "X" * 200 + "ABSENT_MARKER", "y")
    message = str(excinfo.value)
    # The quote is the first 200 characters of old_str: the truncated
    # head is present, the dropped tail is not.
    assert "X" * 200 in message
    assert "ABSENT_MARKER" not in message


def test_edit_file_missing_file_raises(testbed: Path) -> None:
    # Catches: creating new files through edit_file.
    with pytest.raises(ToolError):
        edit_file("missing.py", "a", "b")


def test_edit_file_syntax_error_reports_line_and_writes(
    testbed: Path,
) -> None:
    # Catches: checks run before the write, or a missing syntax-error line.
    (testbed / "app.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    out = edit_file("app.py", "y = 2", "y = (")
    lines = out.splitlines()
    assert lines[0] == "Replaced 1 occurrence(s)"
    assert lines[1].startswith("SYNTAX ERROR introduced: ")
    assert "(line 2)" in lines[1]
    assert lines[1].endswith("— fix it")
    # The edit is on disk BEFORE the checks report it.
    assert (testbed / "app.py").read_text(encoding="utf-8") == (
        "x = 1\ny = (\n"
    )


def test_edit_file_reports_new_undefined_name(testbed: Path) -> None:
    # Catches: a lint walker missing undefined names.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    out = edit_file("app.py", "x = 1", "x = 1\ny = undefined_thing")
    lines = out.splitlines()
    assert lines[1] == "syntax OK"
    assert lines[2] == (
        "LINT VIOLATION: undefined name 'undefined_thing' (line 2)"
    )


def test_edit_file_preexisting_undefined_not_reported(
    testbed: Path,
) -> None:
    # Catches: re-reporting violations the edit did not introduce.
    (testbed / "app.py").write_text("x = ghost\n", encoding="utf-8")
    out = edit_file("app.py", "x = ghost", "x = ghost\nz = other_ghost")
    violations = [
        line for line in out.splitlines() if line.startswith("LINT VIOLATION")
    ]
    assert violations == [
        "LINT VIOLATION: undefined name 'other_ghost' (line 2)"
    ]


def test_edit_file_preedit_unparseable_reports_all(testbed: Path) -> None:
    # Catches: crashing on a pre-broken file.
    (testbed / "app.py").write_text("x = (\n", encoding="utf-8")
    out = edit_file("app.py", "x = (", "x = 1\ny = phantom")
    assert "syntax OK" in out
    assert "LINT VIOLATION: undefined name 'phantom' (line 2)" in out


def test_lint_walker_bindings_prevent_false_positives(
    testbed: Path,
) -> None:
    # Catches: a walker missing a binding form (unpacking, walrus,
    # nonlocal, match, comprehension or except targets).
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    body = (
        "import os\n"
        "from sys import path as p\n"
        "VAR, OTHER = 1, 2\n"
        "n = 0\n"
        "n += 1\n"
        "\n"
        "def fn(param):\n"
        "    total = 0\n"
        "    for i in range(param):\n"
        "        total += i\n"
        "    with open('f') as fh:\n"
        "        pass\n"
        "    vals = [j for j in range(3)]\n"
        "    walrus = [(y := 5)]\n"
        "    def inner():\n"
        "        nonlocal total\n"
        "        total = 2\n"
        "    inner()\n"
        "    return os.path, p, VAR, OTHER, n, total, i, fh, j, y\n"
        "\n"
        "\n"
        "class C:\n"
        "    pass\n"
        "\n"
        "try:\n"
        "    fn(C)\n"
        "except ValueError as e:\n"
        "    print(e)\n"
        "GLOBAL_X = fn(C)\n"
        "global GLOBAL_ALIAS\n"
        "GLOBAL_ALIAS = GLOBAL_X\n"
    )
    out = edit_file("app.py", "x = 1", body)
    assert "syntax OK" in out
    assert "LINT VIOLATION" not in out


# --- seam review rulings (commit 4) ------------------------------------


def test_edit_preserves_crlf_line_endings(testbed: Path) -> None:
    # Catches: newline translation rewriting every line of a CRLF file.
    target = testbed / "win.py"
    target.write_bytes(b"a = 1\r\nb = 2\r\n")
    out = edit_file("win.py", "a = 1", "a = ONE")
    assert "Replaced 1 occurrence(s)" in out
    # One edit must not rewrite the line endings of every line.
    assert target.read_bytes() == b"a = ONE\r\nb = 2\r\n"


def test_list_files_keeps_patch_ignore_dirs(testbed: Path) -> None:
    # Catches: PATCH_IGNORE over-filtering the file listing.
    (testbed / "build").mkdir()
    (testbed / "build" / "out.py").write_text("o = 1\n", encoding="utf-8")
    out = list_files()
    # list_files filters ONLY .git; PATCH_IGNORE scopes searches and
    # patches, not the file listing.
    assert "build/out.py" in out.splitlines()


def test_edit_file_empty_old_str_raises(testbed: Path) -> None:
    # Catches: an empty old_str splicing new_str between every character.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ToolError):
        edit_file("app.py", "", "y = 2")


def test_edit_file_checks_only_python_files(testbed: Path) -> None:
    # Catches: python-only checks applied to non-.py files.
    (testbed / "notes.md").write_text("todo: fix\n", encoding="utf-8")
    out = edit_file("notes.md", "fix", "def broken(:\nundefined_thing(")
    assert out == "Replaced 1 occurrence(s)"


def test_edit_file_star_import_skips_lint(testbed: Path) -> None:
    # Catches: lint false positives on star-import files.
    (testbed / "app.py").write_text("from os import *\n", encoding="utf-8")
    out = edit_file(
        "app.py",
        "from os import *",
        "from os import *\nx = never_defined",
    )
    assert "syntax OK" in out
    assert "LINT VIOLATION" not in out


def test_edit_file_module_dunders_known(testbed: Path) -> None:
    # Catches: __file__ and friends reported as undefined.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    out = edit_file("app.py", "x = 1", "x = 1\nhere = __file__")
    assert "syntax OK" in out
    assert "LINT VIOLATION" not in out


def test_edit_file_match_bindings_are_bound(testbed: Path) -> None:
    # Catches: match captures reported as undefined.
    (testbed / "app.py").write_text("value = 1\n", encoding="utf-8")
    body = (
        "value = 1\n"
        "match value:\n"
        "    case [head, *tail]:\n"
        "        print(head, tail)\n"
        "    case {'k': kept, **others}:\n"
        "        print(kept, others)\n"
        "    case _:\n"
        "        print('none')\n"
    )
    out = edit_file("app.py", "value = 1", body)
    assert "syntax OK" in out
    assert "LINT VIOLATION" not in out


def test_read_file_end_before_start_raises(testbed: Path) -> None:
    # Catches: inverted ranges returning empty output.
    _ten_lines(testbed)
    with pytest.raises(ToolError):
        read_file("ten.py", 5, 3)


def test_read_file_start_beyond_last_line_raises(testbed: Path) -> None:
    # Catches: past-EOF starts returning empty output.
    _ten_lines(testbed)
    with pytest.raises(ToolError) as excinfo:
        read_file("ten.py", 11)
    message = str(excinfo.value)
    assert "11" in message
    assert "10" in message


# --- search tools -------------------------------------------------------


def test_search_code_matches_pinned_format(testbed: Path) -> None:
    # Catches: a wrong path:number separator or lost line text.
    display = (testbed / "pkg" / "core.py").as_posix()
    assert search_code("return") == f"{display}:2     return 1"


def test_search_code_file_pattern(testbed: Path) -> None:
    # Catches: file_pattern matched against absolute paths.
    out = search_code("1", file_pattern="scripts/*")
    display = (testbed / "scripts" / "tool.py").as_posix()
    assert out == f"{display}:1 x = 1"


def test_search_code_invalid_regex_raises(testbed: Path) -> None:
    # Catches: a raw re.error escaping as an internal crash.
    with pytest.raises(ToolError, match="unterminated subpattern"):
        search_code("(")


def test_search_code_no_matches(testbed: Path) -> None:
    # Catches: empty output instead of 'No matches found'.
    assert search_code("zzz_no_such_token") == "No matches found"


def test_search_code_cap_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an uncapped search result.
    (testbed / "big.py").write_text("a = 1\n" * 100, encoding="utf-8")
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 15)
    out = search_code("1")
    first = f"{(testbed / 'big.py').as_posix()}:1 a = 1"
    assert out.splitlines()[0] == first[:15]
    assert out.splitlines()[-1].startswith("[truncated ")


def test_search_code_hit_cap(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unbounded search result.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 1_000_000)
    (testbed / "many.py").write_text(
        "hit_token\n" * sweb.SEARCH_HIT_CAP, encoding="utf-8"
    )
    out = search_code("hit_token")
    assert len(out.splitlines()) == sweb.SEARCH_HIT_CAP
    assert "[capped at" not in out
    (testbed / "many.py").write_text(
        "hit_token\n" * (sweb.SEARCH_HIT_CAP + 1), encoding="utf-8"
    )
    out = search_code("hit_token")
    lines = out.splitlines()
    assert len(lines) == sweb.SEARCH_HIT_CAP + 1
    assert lines[-1] == f"[capped at {sweb.SEARCH_HIT_CAP} hits]"
    assert lines[0].endswith(":1 hit_token")


def test_search_definitions_finds_nested_class_async(testbed: Path) -> None:
    # Catches: a definition search missing nested defs, classes, or async defs.
    (testbed / "code.py").write_text(
        "def outer():\n"
        "    def helper():\n"
        "        pass\n"
        "    return helper\n"
        "\n"
        "class Widget:\n"
        "    def method(self):\n"
        "        pass\n"
        "\n"
        "async def afunc():\n"
        "    pass\n",
        encoding="utf-8",
    )
    display = (testbed / "code.py").as_posix()
    assert (
        search_function_or_class_definition_in_code("helper")
        == f"{display}:2     def helper():"
    )
    assert (
        search_function_or_class_definition_in_code("Widget")
        == f"{display}:6 class Widget:"
    )
    assert (
        search_function_or_class_definition_in_code("method")
        == f"{display}:7     def method(self):"
    )
    assert (
        search_function_or_class_definition_in_code("afunc")
        == f"{display}:10 async def afunc():"
    )
    assert (
        search_function_or_class_definition_in_code("no_such_name")
        == "(no definition found for 'no_such_name')"
    )


def test_search_definitions_empty_name_and_unparseable(
    testbed: Path,
) -> None:
    # Catches: empty-name queries, or crashes on unparseable files.
    with pytest.raises(ToolError):
        search_function_or_class_definition_in_code("")
    (testbed / "broken.py").write_text("def def def(:\n", encoding="utf-8")
    assert (
        search_function_or_class_definition_in_code("def")
        == "(no definition found for 'def')"
    )


def test_search_definitions_hit_cap(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unbounded definition search.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 1_000_000)
    (testbed / "manydefs.py").write_text(
        "def dup():\n    pass\n" * sweb.SEARCH_HIT_CAP, encoding="utf-8"
    )
    out = search_function_or_class_definition_in_code("dup")
    assert len(out.splitlines()) == sweb.SEARCH_HIT_CAP
    assert "[capped at" not in out
    (testbed / "manydefs.py").write_text(
        "def dup():\n    pass\n" * (sweb.SEARCH_HIT_CAP + 1),
        encoding="utf-8",
    )
    out = search_function_or_class_definition_in_code("dup")
    lines = out.splitlines()
    assert len(lines) == sweb.SEARCH_HIT_CAP + 1
    assert lines[-1] == f"[capped at {sweb.SEARCH_HIT_CAP} hits]"


def test_find_references_excludes_def_site(testbed: Path) -> None:
    # Catches: the definition site reported as its own reference.
    (testbed / "defs.py").write_text(
        "def worker():\n    return 1\n\nworker()\n", encoding="utf-8"
    )
    (testbed / "user.py").write_text(
        "from defs import worker\n", encoding="utf-8"
    )
    out = find_references("worker", "defs.py", 1)
    defs_display = (testbed / "defs.py").as_posix()
    user_display = (testbed / "user.py").as_posix()
    assert out.splitlines() == [
        f"{defs_display}:4 worker()",
        f"{user_display}:1 from defs import worker",
    ]


def test_find_references_word_boundaries(testbed: Path) -> None:
    # Catches: substring matches like 'fetch' inside 'fetcher'.
    (testbed / "w.py").write_text(
        "fetch = 1\nfetch()\nfetcher = 2\n", encoding="utf-8"
    )
    out = find_references("fetch", "w.py", 1)
    display = (testbed / "w.py").as_posix()
    # Line 1 is the excluded def site; "fetcher" is not a \bfetch\b match.
    assert out == f"{display}:2 fetch()"


def test_find_references_hit_cap(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unbounded reference search.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 1_000_000)
    (testbed / "defs.py").write_text("tref = 1\n", encoding="utf-8")
    (testbed / "refs.py").write_text(
        "tref = 1\n" * sweb.SEARCH_HIT_CAP, encoding="utf-8"
    )
    out = find_references("tref", "defs.py", 1)
    assert len(out.splitlines()) == sweb.SEARCH_HIT_CAP
    assert "[capped at" not in out
    (testbed / "refs.py").write_text(
        "tref = 1\n" * (sweb.SEARCH_HIT_CAP + 1), encoding="utf-8"
    )
    out = find_references("tref", "defs.py", 1)
    lines = out.splitlines()
    assert len(lines) == sweb.SEARCH_HIT_CAP + 1
    assert lines[-1] == f"[capped at {sweb.SEARCH_HIT_CAP} hits]"


def test_find_references_empty_name_and_escape(testbed: Path) -> None:
    # Catches: empty names or escaping def-site paths.
    with pytest.raises(ToolError):
        find_references("", "defs.py", 1)
    with pytest.raises(ToolError, match="escapes"):
        find_references("x", "../outside.py", 1)


# --- run_tests / run_command / get_patch --------------------------------


def test_run_tests_exit_code_and_exact_tail(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a lost exit code or a mis-ordered output tail.
    script = testbed / "eval.sh"
    script.write_text(
        "echo hello; echo to-err >&2; exit 3\n", encoding="utf-8"
    )
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    out = run_tests()
    assert out == "Exit code: 3\n\nhello\nto-err\n"


def test_run_tests_missing_env_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a default eval script instead of naming the missing variable.
    monkeypatch.delenv("EVAL_SCRIPT_PATH", raising=False)
    with pytest.raises(ToolError, match="EVAL_SCRIPT_PATH"):
        run_tests()


def test_run_tests_timeout_is_observation(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a timeout surfacing as a tool error.
    script = testbed / "slow.sh"
    script.write_text("echo before; sleep 30\n", encoding="utf-8")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    monkeypatch.setattr(sweb, "TEST_TIMEOUT_S", 1.0)
    out = run_tests()
    assert out.startswith("Timed out after 1 s\n\n")
    assert "before" in out


def test_run_tests_tail_bounded(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unbounded output tail.
    script = testbed / "noisy.sh"
    script.write_text("yes A | head -1500\n", encoding="utf-8")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    out = run_tests()
    assert out.startswith("Exit code: 0\n\n")
    body = out.split("\n\n", 1)[1]
    assert len(body) <= sweb.TAIL_CHARS
    assert body.endswith("A\n")


def test_run_tests_no_api_key_forwarded(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the eval script seeing provider keys.
    script = testbed / "envprobe.sh"
    script.write_text(
        "printenv SENSITIVE_API_KEY || echo absent\n", encoding="utf-8"
    )
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    monkeypatch.setenv("SENSITIVE_API_KEY", "x")
    out = run_tests()
    assert out == "Exit code: 0\n\nabsent\n"


def test_run_command_layout(testbed: Path) -> None:
    # Catches: a broken STDOUT/STDERR section layout.
    out = run_command("echo out-line; echo err-line >&2", ".")
    assert out == "Exit code: 0\n\nSTDOUT:\nout-line\n\nSTDERR:\nerr-line"


def test_run_command_nonzero_exit(testbed: Path) -> None:
    # Catches: nonzero exits reported as exit 0.
    out = run_command("exit 7", ".")
    assert out.startswith("Exit code: 7\n\nSTDOUT:\n\n\nSTDERR:\n")


def test_run_command_timeout_observation(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a command timeout surfacing as a tool error.
    monkeypatch.setattr(sweb, "COMMAND_TIMEOUT_S", 1.0)
    out = run_command("echo pre; sleep 30", ".")
    assert out.startswith("Timed out after 1 s\n\n")
    assert "STDOUT:\npre\n" in out


def test_run_command_empty_and_escape(testbed: Path) -> None:
    # Catches: empty commands or escaping workdirs.
    with pytest.raises(ToolError):
        run_command("", ".")
    with pytest.raises(ToolError, match="escapes"):
        run_command("echo hi", "../somewhere")


def test_run_command_cap_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an uncapped command report.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 10)
    out = run_command("echo aaaaaaaaaaaaaaaaaaaa", ".")
    # 20 output characters, first 5 kept: the STDOUT section carries
    # the marker with the exact dropped count.
    assert "[truncated 15 chars]" in out.splitlines()


def test_run_command_no_api_key_forwarded(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: API_KEY variables reaching the child environment.
    monkeypatch.setenv("SECRET_API_KEY", "x")
    out = run_command("printenv SECRET_API_KEY || echo absent", ".")
    assert out == "Exit code: 0\n\nSTDOUT:\nabsent\n\nSTDERR:\n"


def test_get_patch_clean_tree(git_testbed: Path) -> None:
    # Catches: a spurious patch for an unchanged tree.
    assert get_patch() == "No changes detected"


def test_get_patch_modified_tracked_file(git_testbed: Path) -> None:
    # Catches: tracked-file changes missing from the patch.
    (git_testbed / "README.md").write_text("changed\n", encoding="utf-8")
    out = get_patch()
    assert "diff --git a/README.md b/README.md" in out
    assert "+changed" in out


def test_get_patch_includes_new_untracked_file(git_testbed: Path) -> None:
    # Catches: a missing intent-to-add step.
    (git_testbed / "brand_new.py").write_text("n = 1\n", encoding="utf-8")
    out = get_patch()
    assert "diff --git a/brand_new.py b/brand_new.py" in out
    assert "+n = 1" in out


def test_get_patch_excludes_artifacts_from_run_command(
    git_testbed: Path,
) -> None:
    # Catches: build artifacts polluting the patch.
    out = run_command("mkdir -p build && echo x > build/gen.txt", ".")
    assert out.startswith("Exit code: 0")
    # Nothing else changed, and the artifact is PATCH_IGNOREd: the
    # patch is the clean-tree value, NOT a polluted one.
    assert get_patch() == "No changes detected"


def test_get_patch_over_cap_raises(
    git_testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a truncated success instead of an over-cap error.
    (git_testbed / "big_new.py").write_text("x = 1\n" * 100, encoding="utf-8")
    monkeypatch.setattr(sweb, "PATCH_CAP", 50)
    with pytest.raises(ToolError) as excinfo:
        get_patch()
    message = str(excinfo.value)
    assert "50" in message  # names the cap (and the size, which is larger)


def test_get_patch_not_a_repository(testbed: Path) -> None:
    # Catches: raw git failures escaping as internal errors.
    # The plain fixture has a bare .git DIRECTORY, not a repository.
    with pytest.raises(ToolError):
        get_patch()


# --- review nits (commit 8) ---------------------------------------------


def test_get_patch_literal_pathspecs_for_glob_names(
    git_testbed: Path,
) -> None:
    # Catches: glob metacharacters read as pathspec patterns.
    (git_testbed / "weird[1].py").write_text("w = 1\n", encoding="utf-8")
    out = get_patch()
    # A bracketed name must be taken literally by git add -N, not read
    # as a pathspec glob (which matches nothing and fails the add).
    assert "diff --git a/weird[1].py b/weird[1].py" in out
    assert "+w = 1" in out


def test_get_patch_git_timeout_is_tool_error(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a hung git escaping as CommandTimeout.
    fake_bin = testbed / "fakebin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text(
        "#!/bin/sh\n"
        f'case "$*" in *rev-parse*) echo "{testbed}" ;; *) sleep 30 ;; esac\n',
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setattr(sweb, "COMMAND_TIMEOUT_S", 1.0)
    with pytest.raises(ToolError, match=r"git timed out after 1 s"):
        get_patch()


def test_list_files_output_capped(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an uncapped listing.
    long_dir = testbed / "long"
    long_dir.mkdir()
    for i in range(20):
        name = f"{'n' * 40}_{i}.py"
        (long_dir / name).write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 200)
    out = list_files()
    assert out.splitlines()[-1].startswith("[truncated ")


def test_edit_file_output_capped(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an uncapped edit report.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 120)
    body = "x = 1\n" + "".join(f"v{i} = undefined_{i}\n" for i in range(30))
    out = edit_file("app.py", "x = 1", body)
    lines = out.splitlines()
    assert lines[0] == "Replaced 1 occurrence(s)"
    assert lines[1] == "syntax OK"
    assert lines[-1].startswith("[truncated ")


# --- typed seam: fake backend, order independence, base_commit ----------


class FakeBackend:
    """A tiny in-memory Backend: records calls, never touches disk.

    Display paths map to an in-memory dictionary; confinement is
    lexical (the Docker-mode shape). Implements the Backend Protocol.
    """

    def __init__(self, root: str = "/mem/testbed") -> None:
        self.root = root
        self.calls: list[tuple[str, str]] = []
        self.files: dict[str, str] = {
            f"{root}/one.py": "def go():\n    return 1\n",
            f"{root}/pkg/two.py": "t = go()\n",
        }

    def confine(self, raw: str) -> str:
        self.calls.append(("confine", raw))
        display = posixpath.normpath(
            raw if raw.startswith("/") else posixpath.join(self.root, raw)
        )
        if display != self.root and not display.startswith(self.root + "/"):
            raise ToolError(f"path escapes the testbed root: {raw}")
        return display

    def is_dir(self, display: str) -> bool:
        return display in (self.root, f"{self.root}/pkg")

    def is_repo_top_level(self) -> bool:
        return True

    def read_text(self, display: str) -> str:
        self.calls.append(("read_text", display))
        return self.files[display]

    def write_text(self, display: str, text: str) -> None:
        self.calls.append(("write_text", display))
        self.files[display] = text

    def list_files(self, directory: str) -> list[str]:
        self.calls.append(("list_files", directory))
        prefix = (
            ""
            if directory == self.root
            else directory[len(self.root) + 1 :] + "/"
        )
        rels = [
            abs_path[len(self.root) + 1 :]
            for abs_path in self.files
            if directory == self.root
            or abs_path[len(self.root) + 1 :].startswith(prefix)
        ]
        return sorted(rels)

    def relative_of(self, display: str) -> str:
        return display[len(self.root) + 1 :]

    def iter_python_files(self) -> Iterator[tuple[str, str]]:
        self.calls.append(("iter_python_files", ""))
        for abs_path in sorted(self.files):
            if abs_path.endswith(".py"):
                yield abs_path, self.files[abs_path]

    def run(
        self,
        argv: list[str],
        workdir: str,
        stdin: str | None,
        timeout: float,
        *,
        strict: bool = False,
    ) -> sweb.CommandResult:
        self.calls.append(("run", " ".join(argv)))
        return sweb.CommandResult(
            exit_code=0,
            stdout="",
            stderr="",
            dropped_bytes=0,
            abandoned=False,
        )

    def run_shell(
        self,
        command: str,
        workdir: str,
        timeout: float,
        *,
        strict: bool = False,
    ) -> sweb.CommandResult:
        self.calls.append(("run_shell", command))
        return sweb.CommandResult(
            exit_code=0,
            stdout="fake-stdout",
            stderr="",
            dropped_bytes=0,
            abandoned=False,
        )

    def base_commit(self) -> str | None:
        self.calls.append(("base_commit", ""))
        return "f" * 40


def test_all_nine_tools_run_on_fake_backend_without_host_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: tool bodies touching the host filesystem.
    # The discriminating test for the typed seam: TESTBED_PATH points
    # at a directory that does NOT exist on the host, the selection
    # function is patched to return the fake, and every tool still
    # works — proving tool bodies touch no host filesystem.
    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("TESTBED_PATH", str(missing))
    fake: sweb.Backend = FakeBackend()
    monkeypatch.setattr(sweb, "get_backend", lambda: fake)

    assert read_file("one.py") == "1: def go():\n2:     return 1"
    assert ("read_text", "/mem/testbed/one.py") in fake.calls
    listing = list_files(pattern="*.py")
    assert listing.splitlines() == ["one.py", "pkg/two.py"]
    assert ("list_files", "/mem/testbed") in fake.calls
    assert search_code("return") == "/mem/testbed/one.py:2     return 1"
    assert (
        search_function_or_class_definition_in_code("go")
        == "/mem/testbed/one.py:1 def go():"
    )
    refs = find_references("go", "one.py", 1)
    assert refs == "/mem/testbed/pkg/two.py:1 t = go()"
    report = edit_file("pkg/two.py", "t = go()", "u = go()")
    assert report == "Replaced 1 occurrence(s)\nsyntax OK"
    assert fake.files["/mem/testbed/pkg/two.py"] == "u = go()\n"
    assert ("write_text", "/mem/testbed/pkg/two.py") in fake.calls
    out = run_command("echo hi", ".")
    assert out == "Exit code: 0\n\nSTDOUT:\nfake-stdout\n\nSTDERR:\n"
    monkeypatch.setenv("EVAL_SCRIPT_PATH", "/mem/eval.sh")
    assert run_tests() == "Exit code: 0\n\n"
    assert get_patch() == "No changes detected"
    # Nothing was ever created on the host filesystem.
    assert not missing.exists()


def test_search_output_is_order_independent(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: output depending on the backend's enumeration order.
    (testbed / "a.py").write_text("z = 1\n", encoding="utf-8")
    (testbed / "b.py").write_text("y = 1\n", encoding="utf-8")
    normal = search_code("1")
    original = sweb.LocalBackend.iter_python_files

    def reversed_walker(
        backend: sweb.LocalBackend,
    ) -> Iterator[tuple[str, str]]:
        yield from reversed(list(original(backend)))

    monkeypatch.setattr(
        sweb.LocalBackend, "iter_python_files", reversed_walker
    )
    assert search_code("1") == normal


def test_base_commit_first_commit_stable(git_testbed: Path) -> None:
    # Catches: recapturing the base (agent commits hiding earlier work).
    first = sweb.get_backend().base_commit()
    assert first is not None
    (git_testbed / "README.md").write_text("more\n", encoding="utf-8")
    proc = subprocess.run(
        ["git", "commit", "-aqm", "second"],
        cwd=git_testbed,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    # A FRESH backend for the same root still returns the captured
    # first commit: one capture per root per process.
    assert sweb.get_backend().base_commit() == first


def test_base_commit_non_repository_is_none(testbed: Path) -> None:
    # Catches: base capture crashing outside a repository.
    assert sweb.get_backend().base_commit() is None


def test_base_commit_captured_per_root(
    git_testbed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: one shared base for different roots.
    first = sweb.get_backend().base_commit()
    assert first is not None
    other = tmp_path / "second_root"
    other.mkdir()
    (other / "f.txt").write_text("x\n", encoding="utf-8")
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "Test"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "add", "-A"],
        ["git", "commit", "--quiet", "-m", "root2"],
    ):
        proc = subprocess.run(
            argv, cwd=other, capture_output=True, check=False
        )
        assert proc.returncode == 0, proc.stderr
    monkeypatch.setenv("TESTBED_PATH", str(other))
    second = sweb.get_backend().base_commit()
    assert second is not None
    assert second != first
    monkeypatch.setenv("TESTBED_PATH", str(git_testbed))
    assert sweb.get_backend().base_commit() == first


# --- bounded capture with pinned decode policy (commit A) ---------------


def test_backend_run_replaces_invalid_utf8(testbed: Path) -> None:
    # Catches: a raw UnicodeDecodeError on non-UTF-8 output.
    backend = sweb.get_backend()
    result = backend.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'a\\xffb\\n')",
        ],
        str(testbed),
        None,
        10.0,
    )
    assert result.exit_code == 0
    assert result.stdout == "a\ufffdb\n"


def test_run_command_replaces_invalid_utf8(testbed: Path) -> None:
    # Catches: a decode crash in the tool observation.
    out = run_command("printf 'a\\377b'", ".")
    assert out.startswith("Exit code: 0\n\nSTDOUT:\na\ufffdb")
    assert "Traceback" not in out and "UnicodeDecodeError" not in out


def test_backend_run_keeps_crlf_bytes(testbed: Path) -> None:
    # Catches: newline translation corrupting captured output.
    backend = sweb.get_backend()
    result = backend.run(
        [sys.executable, "-c", "print('a\\r\\nb', end='')"],
        str(testbed),
        None,
        10.0,
    )
    # No newline translation: the carriage returns survive.
    assert "\r\n" in result.stdout


def test_backend_run_strict_flag(
    testbed: Path,
) -> None:
    # Catches: strict mode accepting invalid bytes or rejecting valid ones.
    backend = sweb.get_backend()
    with pytest.raises(ToolError, match="not valid UTF-8"):
        backend.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'a\\xffb')",
            ],
            str(testbed),
            None,
            10.0,
            strict=True,
        )
    ok = backend.run(
        [sys.executable, "-c", "print('ok')"],
        str(testbed),
        None,
        10.0,
        strict=True,
    )
    assert ok.stdout == "ok\n"


def test_backend_run_stream_cap_and_dropped_bytes(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: unbounded buffering or a wrong dropped count.
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 10)
    backend = sweb.get_backend()
    result = backend.run(
        [sys.executable, "-c", "print('x' * 1000)"],
        str(testbed),
        None,
        10.0,
    )
    assert len(result.stdout) == 10
    assert result.dropped_bytes == 991  # 1000 chars + newline - kept 10


def test_run_command_dropped_bytes_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: silent loss of over-cap command output.
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 10)
    out = run_command("printf 'xxxxxxxxxxxxxxxxxxxx'", ".")
    # 20 bytes emitted, 10 kept: the marker names the dropped count and
    # is the LAST line of the observation (before the char cap).
    assert out.splitlines()[-1] == "[10 bytes of output were not captured]"


def test_run_tests_dropped_bytes_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: silent loss of over-cap eval output.
    script = testbed / "noisy.sh"
    script.write_text("printf 'xxxxxxxxxxxxxxxxxxxx'\n", encoding="utf-8")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 10)
    out = run_tests()
    assert out.splitlines()[-1] == "[10 bytes of output were not captured]"


def test_backend_run_timeout_descendant_setsid_does_not_hang(
    testbed: Path,
) -> None:
    # Catches: an unbounded drain when a setsid descendant holds the pipes.
    backend = sweb.get_backend()
    script = testbed / "detach.sh"
    # The group leader (bash + sleep 30) is killed at expiry; the
    # detached python leaves the group and keeps the pipes open.
    script.write_text(
        "/usr/bin/python3 -c "
        "'import os; os.setsid(); "
        'open("pid.txt", "w").write(str(os.getpid())); '
        "import time; time.sleep(6)' &\n"
        "echo go\n"
        "sleep 30\n",
        encoding="utf-8",
    )
    started = time.monotonic()
    try:
        with pytest.raises(sweb.CommandTimeout) as excinfo:
            backend.run(["bash", str(script)], str(testbed), None, 1.0)
        # Strengthened: the output printed BEFORE the detach survives
        # the bounded drain (an empty capture is the old bug).
        assert "go" in excinfo.value.stdout
    finally:
        pid_file = testbed / "pid.txt"
        if pid_file.exists():
            try:
                os.kill(
                    int(pid_file.read_text(encoding="utf-8")),
                    signal.SIGKILL,
                )
            except (ProcessLookupError, ValueError):
                pass
    # A descendant that left the process group must not stall the
    # bounded drain (observed: ~6 s unbounded before this fix).
    assert time.monotonic() - started < 5


# --- output capture kept in full (round 4, commit A) -------------------


def test_backend_run_keeps_full_output_under_production_cap(
    testbed: Path,
) -> None:
    # ~322 KiB: above one 64 KiB read chunk, below the 4 MiB cap —
    # the shape that fails when only the first chunk is ever kept.
    backend = sweb.get_backend()
    result = backend.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "for i in range(30000):\n"
                "    sys.stdout.write(f'line {i:05d}\\n')"
            ),
        ],
        str(testbed),
        None,
        30.0,
    )
    assert result.exit_code == 0
    assert result.dropped_bytes == 0
    assert len(result.stdout) == 11 * 30000
    assert result.stdout.split("\n")[0] == "line 00000"
    assert result.stdout.split("\n")[-2] == "line 29999"


def test_run_tests_tail_reaches_final_line(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = testbed / "big.sh"
    script.write_text(
        "i=0\n"
        'while [ $i -lt 30000 ]; do echo "line $i"; i=$((i+1)); done\n'
        "echo 'SUMMARY: all done'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    out = run_tests()
    assert "SUMMARY: all done" in out


def test_backend_run_partial_cap_exact_accounting(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cap that is NOT a multiple of the 64 KiB read size.
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 100_000)
    backend = sweb.get_backend()
    result = backend.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('y' * 249999 + '\\n')",
        ],
        str(testbed),
        None,
        30.0,
    )
    assert result.dropped_bytes == 150_000  # 250000 total - 100000 kept
    assert len(result.stdout) == 100_000


def test_backend_run_exact_cap_zero_dropped(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 100_000)
    backend = sweb.get_backend()
    result = backend.run(
        [sys.executable, "-c", "import sys; sys.stdout.write('y'*100000)"],
        str(testbed),
        None,
        30.0,
    )
    assert result.dropped_bytes == 0
    assert len(result.stdout) == 100_000


# --- capture fixes (tidy round, commit A) ------------------------------


def test_backend_run_captures_output_before_descendant_holds_pipe(
    testbed: Path,
) -> None:
    backend = sweb.get_backend()
    script = testbed / "marker.sh"
    script.write_text(
        "echo MARKER_BEFORE_DETACH\n"
        "/usr/bin/python3 -c 'import time; time.sleep(2)' &\n"
        "echo after\n",
        encoding="utf-8",
    )
    result = backend.run(["bash", str(script)], str(testbed), None, 10.0)
    # The pipe is held open by the backgrounded python: a blocking
    # full-chunk read would strand the first bytes in its buffer and
    # the abandoned reader would return an EMPTY output.
    assert result.exit_code == 0
    assert "MARKER_BEFORE_DETACH" in result.stdout
    assert "after" in result.stdout


def test_backend_run_timeout_wins_over_strict(testbed: Path) -> None:
    backend = sweb.get_backend()
    with pytest.raises(sweb.CommandTimeout):
        backend.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.stdout.buffer.write(b'a\\xffb'); "
                    "sys.stdout.buffer.flush(); "
                    "import time; time.sleep(5)"
                ),
            ],
            str(testbed),
            None,
            1.0,
            strict=True,
        )


def test_run_command_stderr_survives_long_stdout(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 100)
    out = run_command(
        "i=0; while [ $i -lt 500 ]; do printf x; i=$((i+1)); done;"
        " printf '\\n'; echo TRACEBACK_LAST_LINE >&2",
        ".",
    )
    lines = out.splitlines()
    assert lines[0] == "Exit code: 0"  # the exit-code line survives
    assert "STDOUT:" in lines and "STDERR:" in lines  # labels survive
    assert any(line == "TRACEBACK_LAST_LINE" for line in lines)


# --- edge guards (final round) -----------------------------------------


def _run_with_deadline(fn: "Callable[[], object]", deadline: float = 5.0):
    """Run fn in a daemon thread; return (thread, outcome) pairs.

    A tool that HANGS shows up as a still-alive thread instead of
    wedging the whole test suite.
    """
    outcome: list[tuple[str, object]] = []

    def target() -> None:
        try:
            outcome.append(("ok", fn()))
        except BaseException as exc:  # noqa: BLE001 — deliberately
            # broad: the thread boundary turns any failure into data
            # for the assertion.
            outcome.append(("exc", exc))

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=deadline)
    return thread, outcome


def test_read_file_named_pipe_raises_without_hanging(testbed: Path) -> None:
    # Catches: opening a special file blocking the server's event loop
    # until the grader's kill.
    pipe = testbed / "pipe.fifo"
    os.mkfifo(pipe)
    thread, outcome = _run_with_deadline(lambda: read_file("pipe.fifo"))
    assert not thread.is_alive(), "read_file hung on a named pipe"
    kind, value = outcome[0]
    assert kind == "exc" and isinstance(value, ToolError)
    assert "not a regular file" in str(value)


def test_edit_file_named_pipe_raises_without_hanging(testbed: Path) -> None:
    pipe = testbed / "pipe.fifo"
    os.mkfifo(pipe)
    thread, outcome = _run_with_deadline(
        lambda: edit_file("pipe.fifo", "a", "b")
    )
    assert not thread.is_alive(), "edit_file hung on a named pipe"
    kind, value = outcome[0]
    assert kind == "exc" and isinstance(value, ToolError)
    assert "not a regular file" in str(value)


def test_search_tools_skip_named_pipe(testbed: Path) -> None:
    # A named pipe with a .py name must not block the search scope.
    (testbed / "real.py").write_text("marker_token = 1\n", encoding="utf-8")
    os.mkfifo(testbed / "fifo.py")
    display = (testbed / "real.py").as_posix()
    thread, outcome = _run_with_deadline(lambda: search_code("marker_token"))
    assert not thread.is_alive(), "search_code hung on a named pipe"
    assert outcome[0][1] == f"{display}:1 marker_token = 1"
    thread, outcome = _run_with_deadline(
        lambda: search_function_or_class_definition_in_code("marker_token")
    )
    assert not thread.is_alive(), "definition search hung on a named pipe"
    assert outcome[0][1] == "(no definition found for 'marker_token')"
    thread, outcome = _run_with_deadline(
        lambda: find_references("marker_token", "real.py", 1)
    )
    assert not thread.is_alive(), "find_references hung on a named pipe"
    assert outcome[0][1] == "(no references found for 'marker_token')"


def test_get_patch_nested_repo_raises_and_leaves_outer_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: git searching upward — the outer repository's commit,
    # index, and diff must never be touched from an inner testbed.
    outer = tmp_path / "outer_repo"
    outer.mkdir()
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
        ["git", "commit", "--allow-empty", "-qm", "outer"],
    ):
        proc = subprocess.run(
            argv, cwd=outer, capture_output=True, check=False
        )
        assert proc.returncode == 0, proc.stderr
    inner = outer / "plain_inner"
    inner.mkdir()
    monkeypatch.setenv("TESTBED_PATH", str(inner))
    with pytest.raises(ToolError, match="not a git repository root"):
        get_patch()
    # The outer repository's staged and intent-to-add entries are
    # unchanged by the failed patch attempt.
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=outer,
        capture_output=True,
        text=True,
        check=False,
    )
    assert status.stdout == ""
    # An unknown base (outer repository) is None and not cached.
    assert sweb.get_backend().base_commit() is None


def test_repo_top_level_reached_through_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "real_repo"
    repo.mkdir()
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
    ):
        proc = subprocess.run(argv, cwd=repo, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr
    link = tmp_path / "linked_repo"
    link.symlink_to(repo, target_is_directory=True)
    monkeypatch.setenv("TESTBED_PATH", str(link))
    backend = sweb.get_backend()
    # The symlinked path resolves: the top-level check passes.
    assert backend.is_repo_top_level() is True


def test_run_tests_abandoned_capture_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an abandoned capture looking complete — bytes that
    # arrived after the grace are neither captured nor counted, so
    # the observation must say so.
    monkeypatch.setattr(sweb, "DRAIN_GRACE_S", 0.5)
    script = testbed / "abandon.sh"
    script.write_text(
        "echo PRINTED_LINE\n"
        "/usr/bin/python3 -c 'import time; time.sleep(3)' &\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    out = run_tests()
    assert "PRINTED_LINE" in out
    assert out.splitlines()[-1] == (
        "[output capture stopped early: a background process still "
        "holds the output pipe]"
    )


def test_run_command_abandoned_capture_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweb, "DRAIN_GRACE_S", 0.5)
    out = run_command(
        "echo PRINTED_LINE; /usr/bin/python3 -c "
        "'import time; time.sleep(3)' &",
        ".",
    )
    assert "PRINTED_LINE" in out
    assert out.splitlines()[-1] == (
        "[output capture stopped early: a background process still "
        "holds the output pipe]"
    )


def test_backend_run_large_stdin_to_non_reader_times_out(
    testbed: Path,
) -> None:
    # Catches: writing stdin on the main thread BEFORE the timed wait,
    # which deadlocks against a child that never reads.
    backend = sweb.get_backend()
    started = time.monotonic()
    thread, outcome = _run_with_deadline(
        lambda: backend.run(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            str(testbed),
            "z" * (256 * 1024),  # larger than the pipe buffer
            1.0,
        )
    )
    assert not thread.is_alive(), "large stdin deadlocked the capture"
    kind, value = outcome[0]
    assert kind == "exc" and isinstance(value, sweb.CommandTimeout)
    assert time.monotonic() - started < 5


def test_run_command_stderr_tail_cap_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the keep-end branch of the section cap — the marker
    # sits on its own line BEFORE the kept tail.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 100)
    out = run_command(
        "printf 'error-start\\n'; i=0; while [ $i -lt 200 ]; do"
        " printf e >&2; i=$((i+1)); done; printf '\\n' >&2",
        ".",
    )
    lines = out.splitlines()
    # stderr is 200 e's: keep the LAST 50, marker announcing the
    # dropped 150, on its own line BEFORE the kept tail.
    marker_index = lines.index("[truncated 150 chars]")
    assert lines[marker_index - 1] == "STDERR:"
    assert lines[marker_index + 1].startswith("e")
    # stdout was under the limit: shown whole.
    assert "error-start" in lines


# --- tool edge cases from review (commit B) -----------------------------


def test_search_skips_symlinked_python_escaping_root(testbed: Path) -> None:
    # Catches: file symlinks extending the search scope.
    outside_dir = testbed.parent / "sweb_outside_b"
    outside_dir.mkdir(exist_ok=True)
    secret = outside_dir / "secret.py"
    secret.write_text("zzz_marker_token = 1\n", encoding="utf-8")
    link = testbed / "link.py"
    link.symlink_to(secret)
    assert search_code("zzz_marker_token") == "No matches found"
    assert (
        search_function_or_class_definition_in_code("zzz_marker_token")
        == "(no definition found for 'zzz_marker_token')"
    )
    assert (
        find_references("zzz_marker_token", "pkg/core.py", 1)
        == "(no references found for 'zzz_marker_token')"
    )


def test_edit_bom_file_reports_syntax_ok(testbed: Path) -> None:
    # Catches: BOM'd files failing checks or losing the BOM.
    (testbed / "bom.py").write_bytes("\ufeffx = 1\n".encode("utf-8"))
    out = edit_file("bom.py", "x = 1", "x = 2")
    lines = out.splitlines()
    assert lines[0] == "Replaced 1 occurrence(s)"
    assert lines[1] == "syntax OK"
    # The BOM on disk is never altered.
    assert (testbed / "bom.py").read_bytes() == "\ufeffx = 2\n".encode("utf-8")
    (testbed / "bomdef.py").write_bytes(
        "\ufeffdef bommed():\n    pass\n".encode("utf-8")
    )
    display = (testbed / "bomdef.py").as_posix()
    # The BOM is stripped for PARSING only: the reported line keeps
    # the file's own first-character BOM.
    assert (
        search_function_or_class_definition_in_code("bommed")
        == f"{display}:1 \ufeffdef bommed():"
    )


def test_line_numbers_ignore_form_feed(testbed: Path) -> None:
    # Catches: splitlines-style form-feed splitting shifting line numbers.
    (testbed / "ff.py").write_text("a = 1\n\x0cb = 2\n", encoding="utf-8")
    # Python counts lines by newline only: the form feed stays INSIDE
    # line 2 (a \x0c-starting line would shift every later number).
    assert read_file("ff.py") == "1: a = 1\n2: \x0cb = 2"
    display = (testbed / "ff.py").as_posix()
    assert search_code("b = 2") == f"{display}:2 \x0cb = 2"


def test_edit_file_extra_module_dunders_known(testbed: Path) -> None:
    # Catches: the newer module dunder globals reported as undefined.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    body = (
        "x = 1\n"
        "a = __annotations__\n"
        "b = __dict__\n"
        "c = __module__\n"
        "d = __qualname__\n"
        "e = __class__\n"
    )
    out = edit_file("app.py", "x = 1", body)
    assert "syntax OK" in out
    assert "LINT VIOLATION" not in out


def test_edit_file_nul_reports_syntax_error(testbed: Path) -> None:
    # Catches: a NUL byte crashing the checks as an internal ValueError.
    (testbed / "app.py").write_text("x = 1\n", encoding="utf-8")
    out = edit_file("app.py", "x = 1", "x = 1\x00")
    lines = out.splitlines()
    assert lines[0] == "Replaced 1 occurrence(s)"
    assert lines[1].startswith("SYNTAX ERROR introduced: ")
    # A ValueError carries no line number.
    assert "(line " not in lines[1]
    assert lines[1].endswith("— fix it")


def test_read_file_empty_file(testbed: Path) -> None:
    # Catches: empty files erroring on the default start_line.
    (testbed / "empty.py").write_text("", encoding="utf-8")
    assert read_file("empty.py") == ""
    with pytest.raises(ToolError):
        read_file("empty.py", 2)


def test_edit_crlf_file_with_lf_old_str(testbed: Path) -> None:
    # Catches: LF-normalized old_str failing on CRLF files.
    target = testbed / "win2.py"
    target.write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
    # old_str exactly as read_file would hand it over (LF-normalized).
    out = edit_file("win2.py", "b = 2\nc = 3", "b = 9\nc = 8")
    lines = out.splitlines()
    assert lines[0] == "Replaced 1 occurrence(s)"
    assert lines[1] == "syntax OK"
    assert target.read_bytes() == b"a = 1\r\nb = 9\r\nc = 8\r\n"


def test_child_env_drops_lowercase_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a case-sensitive API_KEY filter.
    monkeypatch.setenv("openai_api_key", "x")
    env = sweb._child_env()
    assert "openai_api_key" not in env


def test_list_files_char_cap_then_files_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the files marker cut off by the character cap.
    long_dir = testbed / "cappedir"
    long_dir.mkdir()
    for i in (1, 2, 3):
        name = f"file_{i}_long_name_here.py"
        (long_dir / name).write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sweb, "LIST_LIMIT", 2)
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 15)
    out = list_files(directory="cappedir")
    lines = out.splitlines()
    # The character cap cuts the entries block; the files marker is
    # appended LAST so it always survives.
    assert lines[-1] == "[truncated 1 file]"
    assert any(line.startswith("[truncated ") for line in lines[:-1])


def test_search_tools_never_return_non_python(testbed: Path) -> None:
    # Catches: non-.py files entering search results.
    (testbed / "notes.md").write_text(
        "return\nzzz_marker = 1\n", encoding="utf-8"
    )
    for line in search_code("return").splitlines():
        assert line.split(":")[0].endswith(".py")
    assert (
        find_references("zzz_marker", "notes.md", 2)
        == "(no references found for 'zzz_marker')"
    )


def test_read_file_directory_raises(testbed: Path) -> None:
    # Catches: directories read as empty files.
    with pytest.raises(ToolError):
        read_file("pkg")


def test_run_command_nested_workdir(testbed: Path) -> None:
    # Catches: workdir ignored (commands always run at the root).
    out = run_command("test -f core.py && echo present", "pkg")
    assert out.startswith("Exit code: 0")
    assert "present" in out


def test_intermediate_symlinked_dir_denied(testbed: Path) -> None:
    # Catches: symlinked intermediate directories escaping confinement.
    outside = testbed.parent / "sweb_outside_c"
    outside.mkdir(exist_ok=True)
    (outside / "file.txt").write_text("s = 1\n", encoding="utf-8")
    evil = testbed / "evil"
    evil.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ToolError, match="escapes"):
        read_file("evil/file.txt")
    with pytest.raises(ToolError, match="escapes"):
        list_files(directory="evil")


# --- get_patch against the starting commit (round 3, commit A) ----------


def test_get_patch_includes_staged_changes(git_testbed: Path) -> None:
    # Catches: index-relative diffs losing staged work.
    (git_testbed / "README.md").write_text("staged work\n", encoding="utf-8")
    assert run_command("git add -A", ".").startswith("Exit code: 0")
    # A staged change is part of the work: it must still be in the
    # submitted patch (working-tree-vs-index would lose it).
    assert "+staged work" in get_patch()


def test_get_patch_includes_committed_changes(git_testbed: Path) -> None:
    # Catches: diffs losing committed agent work.
    (git_testbed / "README.md").write_text(
        "committed work\n", encoding="utf-8"
    )
    assert run_command("git add -A && git commit -qm wip", ".").startswith(
        "Exit code: 0"
    )
    # A committed change is also part of the work.
    assert "+committed work" in get_patch()


def test_get_patch_base_captured_at_first_construction(
    git_testbed: Path,
) -> None:
    # Catches: lazy base capture (misses pre-capture commits).
    assert list_files()  # first tool call: the base is captured NOW
    (git_testbed / "README.md").write_text("later work\n", encoding="utf-8")
    assert run_command("git add -A && git commit -qm later", ".").startswith(
        "Exit code: 0"
    )
    assert "+later work" in get_patch()


def test_get_patch_repo_without_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a crash when no base commit exists.
    repo = tmp_path / "no_commits"
    repo.mkdir()
    (repo / "new.py").write_text("n = 1\n", encoding="utf-8")
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
    ):
        proc = subprocess.run(argv, cwd=repo, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr
    monkeypatch.setenv("TESTBED_PATH", str(repo))
    patch = get_patch()  # no HEAD yet: must not error
    assert "diff --git a/new.py b/new.py" in patch
    assert "+n = 1" in patch


def test_get_patch_non_utf8_diff_is_tool_error(git_testbed: Path) -> None:
    # Catches: non-UTF-8 patches decoded silently.
    (git_testbed / "README.md").write_bytes(b"ok\n\xff bad\n")
    with pytest.raises(ToolError, match="not valid UTF-8"):
        get_patch()


# --- tidy round (commit B) ---------------------------------------------


def test_lone_cr_line_numbers_agree(testbed: Path) -> None:
    # Catches: the search scope reading with newline translation while
    # read_file reads raw — line numbers would disagree.
    (testbed / "cr.py").write_bytes(b"a = 1\rb = 2\r")
    assert read_file("cr.py") == "1: a = 1\rb = 2"
    display = (testbed / "cr.py").as_posix()
    assert search_code("b = 2") == f"{display}:1 a = 1\rb = 2"


def test_list_files_git_directory_itself_empty(testbed: Path) -> None:
    # Catches: a .git-component leak into the listing (the docstring
    # promises nothing under .git, including the directory itself).
    assert list_files(directory=".git") == ""


def test_edit_file_crlf_zero_match_quotes_original(testbed: Path) -> None:
    # Catches: the zero-match error quoting CRLF-CONVERTED old_str —
    # the caller typed LF forms and must see them back.
    (testbed / "win5.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    with pytest.raises(ToolError) as excinfo:
        edit_file("win5.py", "missing_a\nmissing_b", "replacement")
    assert "missing_a\\nmissing_b" in str(excinfo.value)


def test_backend_run_empty_argv_raises(testbed: Path) -> None:
    # Catches: an empty argv crashing with IndexError inside the
    # spawn instead of a tool error.
    backend = sweb.get_backend()
    with pytest.raises(ToolError):
        backend.run([], str(testbed), None, 10.0)


def test_run_tests_uses_bash(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: run_tests rewritten to sh — $BASH_VERSINFO exists only
    # under bash, so a sh rewrite fails with exit code 42 here.
    script = testbed / "bashcheck.sh"
    script.write_text(
        'if [ -z "$BASH_VERSINFO" ]; then echo "NOT BASH"; exit 42; fi\n'
        "echo bash-ok\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EVAL_SCRIPT_PATH", str(script))
    out = run_tests()
    assert out.startswith("Exit code: 0")
    assert "bash-ok" in out


def test_get_patch_untracked_file_stable_across_calls(
    git_testbed: Path,
) -> None:
    # Catches: the intent-to-add step making a second call differ.
    (git_testbed / "fresh.py").write_text("f = 1\n", encoding="utf-8")
    first = get_patch()
    second = get_patch()
    assert first == second
    assert "+f = 1" in second


def test_get_patch_base_stays_none_after_first_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unborn-HEAD capture being re-captured later, which
    # would turn the agent's own first commit into the base.
    repo = tmp_path / "unborn_then_commit"
    repo.mkdir()
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
    ):
        proc = subprocess.run(argv, cwd=repo, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr
    monkeypatch.setenv("TESTBED_PATH", str(repo))
    assert sweb.get_backend().base_commit() is None  # unborn: cached
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    proc = subprocess.run(
        ["git", "add", "-A"], cwd=repo, capture_output=True, check=False
    )
    assert proc.returncode == 0
    proc = subprocess.run(
        ["git", "commit", "-qm", "first"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert sweb.get_backend().base_commit() is None  # STILL the empty tree
    patch = get_patch()
    assert "+a = 1" in patch


def test_get_patch_chunks_intent_to_add(
    git_testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a chunking bug dropping files past the first chunk.
    monkeypatch.setattr(sweb, "PATCH_ADD_CHUNK", 5)
    for i in range(12):
        (git_testbed / f"chunk_{i:02d}.py").write_text(
            f"c{i} = 1\n", encoding="utf-8"
        )
    patch = get_patch()
    for i in range(12):
        assert f"+c{i} = 1" in patch


def test_backend_run_stderr_cap_and_dropped(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a stderr stream exempt from the cap or its accounting.
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 100)
    backend = sweb.get_backend()
    result = backend.run(
        [sys.executable, "-c", "import sys; sys.stderr.write('e'*250)"],
        str(testbed),
        None,
        10.0,
    )
    assert len(result.stderr) == 100
    assert result.dropped_bytes == 150


def test_output_cap_exact_no_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a cap marker emitted at EXACTLY the cap boundary.
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 10)
    (testbed / "small.txt").write_text("0123456", encoding="utf-8")
    out = read_file("small.txt")  # exactly 10 characters
    assert out == "1: 0123456"
    assert "[truncated" not in out


def test_list_files_file_path_raises(testbed: Path) -> None:
    # Catches: a file path accepted as a directory listing root.
    with pytest.raises(ToolError, match="not a directory"):
        list_files(directory="README.md")


def test_list_files_empty_directory(testbed: Path) -> None:
    # Catches: an empty directory returning a non-empty observation.
    (testbed / "void").mkdir()
    assert list_files(directory="void") == ""


def test_get_patch_git_config_independent(git_testbed: Path) -> None:
    # Catches: repo git config corrupting the patch.
    # Ten-line tracked file, committed BEFORE the first backend
    # construction (the eager base capture pins the starting commit).
    (git_testbed / "readme_long.md").write_text(
        "".join(f"row {i}\n" for i in range(1, 11)), encoding="utf-8"
    )
    proc = subprocess.run(
        ["git", "add", "-A"],
        cwd=git_testbed,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    proc = subprocess.run(
        ["git", "commit", "-qm", "longfile"],
        cwd=git_testbed,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    # Now change line 5, stage a rename for the renames pin, and set
    # a CRLF worktree change for the autocrlf pin.
    (git_testbed / "readme_long.md").write_text(
        "".join(
            f"row {i}\n" if i != 5 else "row 5 changed\n" for i in range(1, 11)
        ),
        encoding="utf-8",
    )
    assert run_command(
        "git mv pkg/core.py pkg/renamed_core.py", "."
    ).startswith("Exit code: 0")
    (git_testbed / "README.md").write_bytes(b"hello changed\r\n")
    setup = run_command(
        "git config diff.noprefix true"
        " && git config diff.mnemonicPrefix true"
        " && git config diff.renames false"
        " && git config diff.context 8"
        " && git config core.autocrlf true"
        " && git config color.ui always"
        " && printf '#!/bin/sh\\nexit 0\\n' > extdiff.sh"
        " && chmod +x extdiff.sh"
        " && git config diff.external ./extdiff.sh",
        ".",
    )
    assert setup.startswith("Exit code: 0")
    patch = get_patch()
    # Every pinned setting beats the repo's own git config: standard
    # a/ b/ prefixes, no color escapes, the real diff driver, rename
    # detection ON, exactly three context lines, and no CRLF mangling.
    assert "diff --git a/readme_long.md b/readme_long.md" in patch
    assert "rename from" in patch and "rename to" in patch
    assert "@@ -2,7 +2,7 @@" in patch
    assert "+row 5 changed" in patch
    assert "+hello changed\r" in patch
    assert "\x1b[" not in patch


# --- search_code guard, bad paths, retry pin (final round) --------------


def test_search_code_nested_repetition_raises(testbed: Path) -> None:
    # Catches: search_code compiling agent patterns with nested
    # variable repetition — such a pattern on a long line can run for
    # hours and a tool call occupies the server until it returns.
    (testbed / "code.py").write_text(
        "def run():\n    return 1\n", encoding="utf-8"
    )
    for pattern in ("(a+)+", "(?:a+)+", "((a+)+)+"):
        with pytest.raises(ToolError, match="nested repetition"):
            search_code(pattern)


def test_search_code_accepts_useful_patterns(testbed: Path) -> None:
    (testbed / "code.py").write_text(
        "def run():\n    return 1\n", encoding="utf-8"
    )
    display = (testbed / "code.py").as_posix()
    # Two quantifiers SIDE BY SIDE are fine ...
    assert (
        f"{display}:1 def run():"
        in search_code(r"def \w+\(.*\):").splitlines()
    )
    # ... and a FIXED-count repeat may wrap a variable one.
    assert search_code("(a+){3}") == "No matches found"


def test_search_code_skips_long_lines_and_notes_it(testbed: Path) -> None:
    # Catches: running the regex over unbounded line lengths.
    (testbed / "long.py").write_text(
        "x = '" + "z" * 3000 + "needle_token'\nneedle_token = 1\n",
        encoding="utf-8",
    )
    out = search_code("needle_token")
    lines = out.splitlines()
    assert f"{(testbed / 'long.py').as_posix()}:2 needle_token = 1" in lines
    assert "zzz" not in out
    assert lines[-1] == (
        "[1 lines longer than 2000 characters were not searched]"
    )


def test_nul_paths_raise_tool_errors(testbed: Path) -> None:
    # Catches: a NUL byte in a path escaping as a raw ValueError from
    # resolve()/stat() instead of the single tool-error shape.
    with pytest.raises(ToolError):
        read_file("bad\x00path.py")
    with pytest.raises(ToolError):
        edit_file("bad\x00path.py", "a", "b")
    with pytest.raises(ToolError):
        list_files(directory="bad\x00dir")
    with pytest.raises(ToolError):
        run_command("echo hi", "bad\x00workdir")


def test_base_capture_retry_after_unknown_failure(git_testbed: Path) -> None:
    # Catches: an unknown-failure capture being cached permanently, so
    # the retry path would never run. The first capture returns the
    # same None shape the unknown-outcome classification produces.
    real_capture = sweb.LocalBackend._capture_head_commit
    calls = {"n": 0}

    def flaky_capture(self: sweb.LocalBackend) -> str | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return None  # an unknown failure: the root stays UNCACHED
        return real_capture(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sweb.LocalBackend, "_capture_head_commit", flaky_capture)
        # First construction: the EAGER capture hits the unknown
        # failure and leaves the root uncached (unobservable directly
        # — its effect shows in what the retry captures).
        sweb.get_backend()
    # The root stayed uncached: a later construction captures the HEAD
    # of ITS moment (a commit made after the failure).
    (git_testbed / "later.py").write_text("l = 1\n", encoding="utf-8")
    proc = subprocess.run(
        ["git", "add", "-A"], cwd=git_testbed, capture_output=True, check=False
    )
    assert proc.returncode == 0
    proc = subprocess.run(
        ["git", "commit", "-qm", "later"],
        cwd=git_testbed,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=git_testbed,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    first = sweb.get_backend().base_commit()
    assert first is not None
    assert first == head


def test_get_patch_missing_base_commit_is_tool_error(
    git_testbed: Path,
) -> None:
    # Catches: a missing base object producing a silently wrong patch.
    assert list_files()  # first construction captures the base
    base = sweb.get_backend().base_commit()
    assert base is not None
    for command in (
        "git checkout --orphan fresh2",
        "git add -A && git commit -qm fresh2",
        "git branch -D main || true; git branch -D master || true; true",
        "git reflog expire --expire=now --all && git gc --prune=now --quiet",
    ):
        assert run_command(command, ".").startswith("Exit code: 0"), command
    # The captured base object no longer exists: an explicit tool
    # error carrying git's message, not a silently wrong patch.
    with pytest.raises(ToolError, match="bad object") as excinfo:
        get_patch()
    assert base[:8] in str(excinfo.value)


# --- get_patch edge cases and review nits (round 4, commit B) ----------


def test_get_patch_unborn_repo_shows_staged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "unborn_staged"
    repo.mkdir()
    (repo / "kept.py").write_text("k = 1\n", encoding="utf-8")
    for argv in (
        ["git", "init"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
        ["git", "add", "-A"],  # STAGED, but no commit exists yet
    ):
        proc = subprocess.run(argv, cwd=repo, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr
    monkeypatch.setenv("TESTBED_PATH", str(repo))
    patch = get_patch()
    # No base commit: diff against the EMPTY TREE, not the index —
    # a staged file must still be in the submitted patch.
    assert "diff --git a/kept.py b/kept.py" in patch
    assert "+k = 1" in patch


def test_get_patch_second_call_returns_same_patch(git_testbed: Path) -> None:
    (git_testbed / "README.md").write_text("stable\n", encoding="utf-8")
    first = get_patch()
    second = get_patch()
    assert first == second


def test_find_references_line_below_one_raises(testbed: Path) -> None:
    (testbed / "d.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ToolError):
        find_references("x", "d.py", 0)


def test_find_references_regex_special_name(testbed: Path) -> None:
    (testbed / "spec.py").write_text("ab = 1\na + b = ab\n", encoding="utf-8")
    (testbed / "spec2.py").write_text("y = a+b\n", encoding="utf-8")
    refs = find_references("a+b", "spec.py", 2)
    # 'a+b' unescaped is a regex matching 'ab': the spec.py 'ab' lines
    # must NOT be reported (and spec.py:2 is the excluded def site).
    assert "spec.py:1 ab = 1" not in refs
    assert "spec.py:2" not in refs
    display = (testbed / "spec2.py").as_posix()
    assert refs == f"{display}:1 y = a+b"


def test_edit_file_non_utf8_raises(testbed: Path) -> None:
    (testbed / "bin.py").write_bytes(b"x = 1\n\xffbroken\n")
    with pytest.raises(ToolError):
        edit_file("bin.py", "x = 1", "x = 2")


def test_testbed_path_not_a_directory_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    not_dir = tmp_path / "plain_file.txt"
    not_dir.write_text("x\n", encoding="utf-8")
    monkeypatch.setenv("TESTBED_PATH", str(not_dir))
    with pytest.raises(ToolError, match="TESTBED_PATH"):
        read_file("anything.py")


def test_get_patch_includes_deleted_tracked_file(git_testbed: Path) -> None:
    assert run_command("git rm -q README.md", ".").startswith("Exit code: 0")
    patch = get_patch()
    assert "deleted file mode" in patch
    assert "b/README.md" in patch


def test_main_dispatches_http_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str | None] = []

    class FakeServer:
        def run(self, transport: str | None = None) -> None:
            calls.append(transport)

    monkeypatch.setattr(sweb, "mcp", FakeServer())
    monkeypatch.setattr(sys, "argv", ["mcp_tools_swebench.py", "http"])
    sweb.main()
    monkeypatch.setattr(sys, "argv", ["mcp_tools_swebench.py"])
    sweb.main()
    # stdio is FastMCP's default: main passes no explicit transport.
    assert calls == ["streamable-http", None]


def test_get_patch_skips_untracked_non_utf8_name(
    git_testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (git_testbed / "good.py").write_text("g = 1\n", encoding="utf-8")
    original_run = sweb.LocalBackend.run

    def run_with_undecodable_name(
        self: sweb.LocalBackend,
        argv: list[str],
        workdir: str,
        stdin: str | None,
        timeout: float,
        *,
        strict: bool = False,
    ) -> sweb.CommandResult:
        result = original_run(
            self, argv, workdir, stdin, timeout, strict=strict
        )
        if argv[:2] == ["git", "ls-files"]:
            # Simulate a name the host could not decode (Linux ext4
            # allows raw bytes; this host's APFS rejects them).
            injected = result.stdout.replace(
                "\x00", "\x00bad\ufffdname.txt\x00", 1
            )
            return sweb.CommandResult(
                result.exit_code,
                injected,
                result.stderr,
                result.dropped_bytes,
                result.abandoned,
            )
        return result

    monkeypatch.setattr(sweb.LocalBackend, "run", run_with_undecodable_name)
    patch = get_patch()  # must not fail on the undecodable NAME
    assert "+g = 1" in patch
    assert "bad" not in patch


def test_run_command_marker_survives_char_cap(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweb, "STREAM_CAP_BYTES", 10)
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 25)
    out = run_command("printf 'xxxxxxxxxxxxxxxxxxxx'", ".")
    assert out.splitlines()[-1] == "[10 bytes of output were not captured]"


def test_run_command_crlf_sections_have_no_trailing_cr(testbed: Path) -> None:
    out = run_command("printf 'a\\r\\n'; printf 'e\\r\\n' >&2", ".")
    # The section CLOSER strips CR and LF: no bare \r sits before
    # STDERR: or at the very end of the report.
    assert "\r\n\nSTDERR:" not in out
    assert not out.endswith("\r")


def test_edit_single_line_old_str_multiline_new_crlf(testbed: Path) -> None:
    target = testbed / "win3.py"
    target.write_bytes(b"a = 1\r\nb = 2\r\n")
    out = edit_file("win3.py", "b = 2", "b = 9\nc = 8")
    assert out.splitlines()[0] == "Replaced 1 occurrence(s)"
    # A consistently-CRLF file converts BARE line feeds in new_str
    # even on the direct (non-retry) path.
    assert target.read_bytes() == b"a = 1\r\nb = 9\r\nc = 8\r\n"


def test_edit_crlf_new_str_never_double_converted(testbed: Path) -> None:
    target = testbed / "win4.py"
    target.write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
    # The LF old_str forces the retry path; the new_str ALREADY has
    # CRLF: converting its bare line feeds must leave it untouched.
    out = edit_file("win4.py", "b = 2\nc = 3", "b = 9\r\nc = 8")
    assert out.splitlines()[0] == "Replaced 1 occurrence(s)"
    body = target.read_bytes()
    assert b"\r\r" not in body  # no CR CR LF anywhere
    assert body == b"a = 1\r\nb = 9\r\nc = 8\r\n"
