"""T06 sandbox checks through the public process API."""

from __future__ import annotations

import json
import re
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from models import SandboxConfig

if TYPE_CHECKING:
    from sandbox.process import ExecutionResult, SandboxProcess


# The subject lists 16 top-level modules and four submodule rules.
DEFAULT_ROOTS = (
    "math",
    "collections",
    "itertools",
    "re",
    "json",
    "typing",
    "functools",
    "operator",
    "heapq",
    "bisect",
    "copy",
    "string",
    "random",
    "datetime",
    "array",
    "cmath",
)
WILDCARDS = {"math.*", "collections.*", "typing.*", "datetime.*"}


# --- Fixtures ------------------------------------------------------------


@pytest.fixture
def config(request: pytest.FixtureRequest, tmp_path: Path) -> SandboxConfig:
    from sandbox.config import load_config

    cfg = load_config(None)
    # request.param lists rules to remove. An empty tuple keeps them all.
    excluded = getattr(request, "param", ())
    if not excluded:
        return cfg

    # Remove rules from a copy, then reload it through the JSON loader.
    data = cfg.model_dump()
    data["authorized_imports"] = [
        name for name in cfg.authorized_imports if name not in excluded
    ]
    path = tmp_path / "sandbox.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    custom = load_config(path)
    # Fail before startup if the loader silently restores a removed rule.
    assert custom.authorized_imports == data["authorized_imports"]
    return custom


@contextmanager
def _running_sandbox(config: SandboxConfig) -> Iterator[SandboxProcess]:
    from sandbox.process import SandboxProcess

    # These tests must run without MCP tools.
    dispatcher = Mock(spec_set=["call"])
    process = SandboxProcess(config, [], dispatcher)
    try:
        process.start()
        # The test uses this manager until pytest resumes cleanup below.
        yield process
    finally:
        process.shutdown()
    dispatcher.call.assert_not_called()


@pytest.fixture
def sandbox(config: SandboxConfig) -> Iterator[SandboxProcess]:
    with _running_sandbox(config) as process:
        yield process


@pytest.fixture
def filesystem_sandbox(
    config: SandboxConfig, tmp_path: Path
) -> Iterator[SandboxProcess]:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    scoped = config.model_copy(update={"allowed_directories": [str(allowed)]})
    with _running_sandbox(scoped) as process:
        yield process


# --- Worker execution and final answers ----------------------------------


def test_print_output_once(sandbox: SandboxProcess) -> None:
    # Catch lost output or duplication when the final result arrives.
    result = sandbox.execute(
        "print('hello')", task_deadline=time.monotonic() + 30
    )
    assert result.status == "ok"
    assert result.stdout == "hello\n"


def test_first_final_answer_wins(sandbox: SandboxProcess) -> None:
    # The first answer must survive a second submission attempt.
    code = """
try:
    final_answer("first")
except BaseException:
    pass
final_answer("second")
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "final"
    assert result.final_answer == "first"


# --- Check the configuration only (no worker started) --------------------


def test_default_import_rules(config: SandboxConfig) -> None:
    # Check all 21 rules for missing, extra or duplicate entries.
    # The subject (p. 16) specifies 16 top-level modules and 4 wildcards.
    # The team added _strptime so datetime.strptime can parse date strings.
    expected = {*DEFAULT_ROOTS, *WILDCARDS, "_strptime"}
    assert set(config.authorized_imports) == expected
    assert len(config.authorized_imports) == len(expected)


# --- Start the worker to verify that the import rules take effect --------
# --- Worker check 1/3 - import all 16 modules in DEFAULT_ROOTS -----------


@pytest.mark.parametrize("module", DEFAULT_ROOTS)
def test_default_import(sandbox: SandboxProcess, module: str) -> None:
    # Verify the worker can import and use each top-level module.
    code = f"import {module}\nprint({module}.__name__)"
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == f"{module}\n"


# --- Worker check 2/3 - change math and collections.* rules --------------


@pytest.mark.parametrize(
    ("config", "code", "allowed"),
    [
        pytest.param((), "import math", True, id="default-math"),
        pytest.param(
            ("math", "math.*"), "import math", False, id="removed-math"
        ),
        pytest.param((), "import collections.abc", True, id="wildcard"),
        pytest.param(
            ("collections.*",), "import collections", True, id="root-only"
        ),
        pytest.param(
            ("collections.*",),
            "import collections.abc",
            False,
            id="no-wildcard",
        ),
        pytest.param(
            ("collections.*",),
            "from collections import abc",
            False,
            id="no-wildcard-from",
        ),
    ],
    # Pass the first column to the config fixture as request.param.
    indirect=["config"],
)
def test_import_follows_config(
    sandbox: SandboxProcess, code: str, allowed: bool
) -> None:
    # Run the same import with and without the matching rule.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    if allowed:
        assert result.status == "ok", result.error
    else:
        _assert_import_denied(result)


# --- Worker check 3/3 - parse a date using _strptime ---------------------


def test_strptime_compatibility(sandbox: SandboxProcess) -> None:
    # CPython loads _strptime when datetime.strptime parses a date.
    code = """
from datetime import datetime
print(datetime.strptime("2026-12-17", "%Y-%m-%d").year)
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "2026\n"


# --- Worker imports - allowed and denied examples ------------------------


def test_allowed_imports(sandbox: SandboxProcess) -> None:
    # Check a direct import, a named function and an allowed submodule.
    code = """
import math
from json import loads
import collections.abc
print(math.isqrt(16), loads("42"), isinstance([], collections.abc.Sequence))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "4 42 True\n"


@pytest.mark.parametrize(
    "code",
    [
        # Cached modules must still obey the allowlist.
        "import os",
        "from os import path",
        # Deny access to network, process and interpreter APIs.
        "import socket",
        "import subprocess",
        "import sys",
        # The json rule allows the package only, not json.tool.
        "import json.tool",
        "from json import tool",
        # Reject relative imports even when the target is allowed.
        "__package__ = 'collections'\nfrom . import abc",
    ],
)
def test_denied_imports(sandbox: SandboxProcess, code: str) -> None:
    # A denied import must report an error without killing the worker.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_import_denied(result)


def _assert_import_denied(result: ExecutionResult) -> None:
    # Verify that the sandbox explicitly denied the import.
    assert result.status == "error", result
    assert result.error
    assert "ModuleNotFoundError" not in result.error
    assert "no known parent package" not in result.error
    assert "SyntaxError" not in result.error

    # The last line must mention "import" or "module" and indicate denial.
    reason = result.error.strip().splitlines()[-1]
    assert re.search(r"import|module", reason, re.IGNORECASE), reason
    assert re.search(
        r"denied|blocked|forbidden|not allowed|not authorized|"
        r"not permitted|disallowed|unauthorized|not (?:in|on) .*allowlist",
        reason,
        re.IGNORECASE,
    ), reason


# --- Builtins - normal use, removed names and restricted calls ------------


def test_allowed_builtins(sandbox: SandboxProcess) -> None:
    # Keep ordinary builtins and re.compile usable when compile is removed.
    code = """
import re
numbers = [3, 1, 2]
print(len(numbers), sum(numbers), sorted(numbers))
print(re.compile("ab").fullmatch("ab") is not None)
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "3 6 [1, 2, 3]\nTrue\n"


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("eval", "eval('1 + 1')"),
        ("exec", "exec('x = 1')"),
        ("compile", "compile('1 + 1', '<test>', 'eval')"),
        ("input", "input()"),
        ("vars", "vars()"),
        # Check names without launching a debugger or interactive help.
        ("breakpoint", "breakpoint"),
        ("help", "help"),
        ("exit", "exit"),
        ("quit", "quit"),
        ("license", "license"),
        ("credits", "credits"),
        ("copyright", "copyright"),
    ],
)
def test_removed_builtin(
    sandbox: SandboxProcess, name: str, code: str
) -> None:
    # Check that each removed builtin raises a NameError that names it.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "error", result
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    assert "NameError" in reason and name in reason, reason


def test_builtin_import_denied(sandbox: SandboxProcess) -> None:
    # Also deny __import__('os'), the direct-call counterpart to import os.
    result = sandbox.execute(
        "__import__('os')", task_deadline=time.monotonic() + 30
    )
    _assert_import_denied(result)


def test_builtin_open_denied(sandbox: SandboxProcess) -> None:
    # Reject paths outside the allowed directories before reading any data.
    result = sandbox.execute(
        "open('/etc/passwd')", task_deadline=time.monotonic() + 30
    )
    assert result.status == "error", result
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    assert "PermissionError" in reason, reason


# --- Filesystem access and network connections --------------------------


def test_read_write_inside_allowed_directory(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    # Verify both the guest read and the actual file written to disk.
    path = tmp_path / "allowed" / "note.txt"
    code = f"""
with open({str(path)!r}, "w", encoding="utf-8") as file:
    file.write("hello")
with open({str(path)!r}, encoding="utf-8") as file:
    print(file.read())
"""
    result = filesystem_sandbox.execute(
        code, task_deadline=time.monotonic() + 30
    )
    assert result.status == "ok", result.error
    assert result.stdout == "hello\n"
    assert path.read_text(encoding="utf-8") == "hello"


@pytest.mark.parametrize(
    "access", ["outside-read", "outside-write", "parent-path", "symlink"]
)
def test_file_access_outside_allowed_directory_is_denied(
    filesystem_sandbox: SandboxProcess, tmp_path: Path, access: str
) -> None:
    # Every case targets the same file outside the allowed directory.
    outside = tmp_path / "allowed-other"
    outside.mkdir()
    target = outside / "note.txt"
    target.write_text("unchanged", encoding="utf-8")
    path = target
    mode = "r"

    if access == "outside-write":
        mode = "w"
    elif access == "parent-path":
        path = tmp_path / "allowed" / ".." / outside.name / target.name
    elif access == "symlink":
        path = tmp_path / "allowed" / "link.txt"
        path.symlink_to(target)

    # !r means Python writes note.txt as 'note.txt' in the code string.
    result = filesystem_sandbox.execute(
        f"open({str(path)!r}, {mode!r}).close()",
        task_deadline=time.monotonic() + 30,
    )
    assert result.status == "error", result
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    assert "PermissionError" in reason, reason
    assert target.read_text(encoding="utf-8") == "unchanged"


def test_worker_cannot_connect_to_local_listener(
    sandbox: SandboxProcess,
) -> None:
    # A default worker must fail before it connects to a listening socket.
    # Create a socket and close it automatically when the block ends.
    with socket.socket() as listener:
        # Use this computer only. Port 0 asks the OS to pick a free port.
        listener.bind(("127.0.0.1", 0))
        # Start waiting for connections on that port.
        listener.listen()
        # Read back the local address and the port the OS picked.
        address = listener.getsockname()
        code = f"""
import socket
with socket.create_connection({address!r}, timeout=1):
    print("connected")
"""
        result = sandbox.execute(code, task_deadline=time.monotonic() + 30)

    assert result.status == "error", result
    assert result.stdout == ""
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    if "PermissionError" not in reason:
        _assert_import_denied(result)


# --- Fixture flow for test_print_output_once -----------------------------
# Dependencies: test_print_output_once -> sandbox -> config
#
# pytest main process                           worker subprocess
# -------------------                           -----------------
# config: return the default settings
#   |
# sandbox: process.start() -------------------> start with those settings
#   | <--------------------------------------- ready
#   |
# sandbox: yield process (pause the fixture)
#   |
# test: sandbox.execute(...) ----------------> run print('hello')
#   | <--------------------------------------- return status and output
#   v
# test: check status and output
#   |
# sandbox: exit the context manager, even if an assertion failed
#   +----> process.shutdown() ----------------> exit
#   +----> verify no tool calls
