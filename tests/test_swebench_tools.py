"""Tests for mcp_tools_swebench (T10, local mode): I/O backend seam,
TESTBED_PATH confinement, read_file, and list_files.

The tools are called directly as plain functions; the FastMCP wiring
is exercised separately (live stdio smoke, later task leg).
"""

import sys
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import mcp_tools_swebench as sweb
from mcp_tools_swebench import list_files, read_file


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


# --- confinement -------------------------------------------------------


def test_unset_testbed_path_denied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TESTBED_PATH", raising=False)
    with pytest.raises(ToolError, match="TESTBED_PATH"):
        read_file("pkg/core.py")


def test_read_inside_root_relative_and_absolute(testbed: Path) -> None:
    expected = "1: def run():\n2:     return 1"
    assert read_file("pkg/core.py") == expected
    assert read_file(str(testbed / "pkg" / "core.py")) == expected


def test_benign_dotdot_normalized(testbed: Path) -> None:
    expected = "1: def run():\n2:     return 1"
    assert read_file("pkg/../pkg/core.py") == expected


def test_dotdot_escape_denied(testbed: Path) -> None:
    outside = testbed.parent / "outside_dotdot.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    with pytest.raises(ToolError, match="escapes"):
        read_file("../outside_dotdot.py")


def test_absolute_outside_denied(testbed: Path) -> None:
    outside = testbed.parent / "outside_abs.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    with pytest.raises(ToolError, match="escapes"):
        read_file(str(outside))


def test_symlink_escape_denied(testbed: Path) -> None:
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
    assert read_file("pkg/core.py") == "1: def run():\n2:     return 1"


def test_read_file_line_ranges(testbed: Path) -> None:
    (testbed / "ten.py").write_text(
        "\n".join(f"line{i}" for i in range(1, 11)) + "\n", encoding="utf-8"
    )
    assert read_file("ten.py", 2, 4) == "2: line2\n3: line3\n4: line4"
    assert read_file("ten.py", 9) == "9: line9\n10: line10"
    assert read_file("ten.py", 1, 1) == "1: line1"
    assert read_file("ten.py", 5, 3) == ""


def test_read_file_missing_file_raises(testbed: Path) -> None:
    with pytest.raises(ToolError):
        read_file("nope.py")


def test_read_file_non_utf8_raises(testbed: Path) -> None:
    (testbed / "bin.dat").write_bytes(b"\xff\xfe\x00binary")
    with pytest.raises(ToolError):
        read_file("bin.dat")


def test_output_cap_marker(
    testbed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweb, "OUTPUT_CAP", 5)
    full = "1: def run():\n2:     return 1"
    expected = full[:5] + f"\n[truncated {len(full) - 5} chars]"
    assert read_file("pkg/core.py") == expected


# --- list_files --------------------------------------------------------


def test_list_files_relative_sorted_git_filtered(testbed: Path) -> None:
    assert list_files().splitlines() == [
        "README.md",
        "pkg/__init__.py",
        "pkg/core.py",
        "scripts/tool.py",
    ]


def test_list_files_nested_git_and_pattern(testbed: Path) -> None:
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
    monkeypatch.setattr(sweb, "LIST_LIMIT", 3)
    out = list_files()
    lines = out.splitlines()
    assert lines[:3] == ["README.md", "pkg/__init__.py", "pkg/core.py"]
    assert lines[3] == "[truncated 1 files]"


def test_list_files_directory_outside_root_denied(testbed: Path) -> None:
    with pytest.raises(ToolError, match="escapes"):
        list_files(directory=str(testbed.parent))


def test_list_files_missing_directory_raises(testbed: Path) -> None:
    with pytest.raises(ToolError):
        list_files(directory="missing_dir")


# --- I/O backend seam (operation contract for T23) ---------------------


def test_get_backend_is_local(testbed: Path) -> None:
    backend = sweb.get_backend()
    assert isinstance(backend, sweb.LocalBackend)
    assert backend.root == testbed.resolve()


def test_backend_write_read_roundtrip(testbed: Path) -> None:
    backend = sweb.get_backend()
    target = testbed / "new.txt"
    backend.write_text(target, "a\nb\n")
    assert backend.read_text(target) == "a\nb\n"


def test_backend_run_no_shell_stdin_exit(testbed: Path) -> None:
    backend = sweb.get_backend()
    code, out, err = backend.run(
        [sys.executable, "-c", "print('hi')"], testbed, None, 10.0
    )
    assert (code, out.strip(), err) == (0, "hi", "")
    code, out, err = backend.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('bad'); sys.exit(3)",
        ],
        testbed,
        None,
        10.0,
    )
    assert (code, out, err) == (3, "", "bad")
    code, out, err = backend.run(
        [sys.executable, "-c", "import sys; print(sys.stdin.read())"],
        testbed,
        "ping",
        10.0,
    )
    assert (code, out.strip()) == (0, "ping")
    # "echo hi" as ONE argv entry must fail: no shell joins it.
    with pytest.raises(ToolError):
        backend.run(["echo hi"], testbed, None, 10.0)


def test_backend_run_timeout_raises(testbed: Path) -> None:
    backend = sweb.get_backend()
    with pytest.raises(ToolError, match="timed out"):
        backend.run(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            testbed,
            None,
            1.0,
        )


def test_backend_run_shell(testbed: Path) -> None:
    backend = sweb.get_backend()
    code, out, err = backend.run_shell("printf 'a\\nb'", testbed, 10.0)
    assert (code, out, err) == (0, "a\nb", "")


def test_iter_python_files_skips_git_and_artifacts(testbed: Path) -> None:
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
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("MY_API_KEY_2", "x")
    env = sweb._child_env()
    assert "OPENAI_API_KEY" not in env
    assert "MY_API_KEY_2" not in env
    assert "PATH" in env
