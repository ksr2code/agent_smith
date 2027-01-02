"""The tests check how the Worker restricts and runs user code.
T07 L387-395 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import builtins
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sandbox.attributes import compile_checked
from sandbox.config import load_config
from sandbox.security import REMOVED_BUILTINS
from sandbox.worker import (
    FinalAnswerSignal,
    ImportGate,
    final_answer,
    install_restrictions,
    make_checked_open,
    take_final_answer,
)


def test_restricted_scope(tmp_path: Path) -> None:
    # Exercise the actual replacements while keeping Python's builtins intact.
    config = load_config(None)
    config.allowed_directories = [str(tmp_path)]
    scope: dict[str, Any] = {"__name__": "sample"}
    original = vars(builtins).copy()
    install_restrictions(scope, config, ImportGate(config.authorized_imports))
    allowed = scope["__builtins__"]
    assert REMOVED_BUILTINS.isdisjoint(allowed)
    assert vars(builtins) == original
    code = compile_checked(
        'import math\nresult = "{}".format(getattr(math, "pi"))'
    )
    exec(code, scope)  # noqa: S102
    assert scope["result"] == "3.141592653589793"
    assert allowed["final_answer"] is final_answer
    # ❌ sys is outside the import allowlist.
    with pytest.raises(ImportError):
        allowed["__import__"]("sys")
    # ❌ Path is outside the allowed directory.
    with pytest.raises(PermissionError):
        allowed["open"](tmp_path.parent / "outside")
    # ❌ __dict__ is restricted for all four attribute operations.
    for name in ("getattr", "hasattr", "delattr"):
        with pytest.raises(PermissionError):
            allowed[name](object(), "__dict__")
    with pytest.raises(PermissionError):
        allowed["setattr"](object(), "__dict__", {})


def test_open_inside_resolved_root(tmp_path: Path) -> None:
    # A configured symlink and its real directory must agree.
    root = tmp_path / "files"
    root.mkdir()
    link = tmp_path / "link"
    link.symlink_to(root)
    checked_open = make_checked_open([str(link)])
    with checked_open(link / "note", "w", encoding="utf-8") as file:
        file.write("saved")
    with checked_open(root / "note", "rb") as file:
        assert file.read() == b"saved"


@pytest.mark.parametrize("mode", ["r", "w", "a", "x", "r+", "wb"])
def test_open_denies_outside_paths(tmp_path: Path, mode: str) -> None:
    # A shared prefix, parent traversal or symlink must not grant access.
    root = tmp_path / "files"
    root.mkdir()
    outside = tmp_path / "files_other"
    outside.write_text("original")
    link = root / "link"
    link.symlink_to(outside)
    checked_open = make_checked_open([str(root)])
    for path in (outside, root / ".." / outside.name, link):
        with pytest.raises(PermissionError, match="files"):
            checked_open(path, mode)
    assert outside.read_text() == "original"


def test_open_requires_a_checked_path(tmp_path: Path) -> None:
    # Neither a descriptor nor a custom opener may choose the file.
    checked_open = make_checked_open([str(tmp_path)])
    # ❌ A file descriptor does not provide a path.
    with pytest.raises(PermissionError):
        checked_open(0)
    # ❌ Only the default opener is allowed.
    with pytest.raises(PermissionError):
        checked_open(tmp_path / "note", opener=object())
    # ❌ No directory is allowed when the list is empty.
    with pytest.raises(PermissionError):
        make_checked_open([])(tmp_path / "note")


def test_first_answer_survives_caught_signal() -> None:
    # An empty first answer still wins and must not leak to the next run.
    # except Exception does not catch FinalAnswerSignal.
    assert not issubclass(FinalAnswerSignal, Exception)
    for answer in ("", "second"):
        with pytest.raises(FinalAnswerSignal):
            final_answer(answer)
    # The first submission was an empty string. It still counts.
    assert take_final_answer() == ""
    # The first take cleared the saved answer.
    assert take_final_answer() is None


def test_child_limits_leave_parent_limits_unchanged() -> None:
    # Setting limits in the child leaves the parent's limits unchanged.
    code = """
import resource
import sys
from sandbox.config import load_config
from sandbox.worker import apply_resource_limits

config = load_config(None)
config.max_execution_time_seconds = 17
config.max_memory_mb = 256
usage = resource.getrusage(resource.RUSAGE_SELF)
minimum = int(usage.ru_utime + usage.ru_stime) + 77
apply_resource_limits(config)
cpu, hard = resource.getrlimit(resource.RLIMIT_CPU)
usage = resource.getrusage(resource.RUSAGE_SELF)
maximum = int(usage.ru_utime + usage.ru_stime) + 77
assert minimum <= cpu <= maximum or (cpu == hard and 0 < hard < minimum)
if sys.platform != "darwin" and hasattr(resource, "RLIMIT_AS"):
    memory, hard = resource.getrlimit(resource.RLIMIT_AS)
    expected = config.max_memory_mb * 1024 * 1024
    assert memory == expected or (memory == hard and 0 < hard < expected)
"""
    before = resource.getrlimit(resource.RLIMIT_CPU)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15)
    assert resource.getrlimit(resource.RLIMIT_CPU) == before
