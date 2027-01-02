"""The tests use the parent to run code in a Worker and check the result.
T06 L260-315 | docs/planning/IMPLEMENTATION_PLAN.md
"""

from __future__ import annotations

import json
import re
import socket
import sys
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
def config() -> SandboxConfig:
    from sandbox.config import load_config

    return load_config(None)


def _without_import_rules(
    cfg: SandboxConfig, tmp_path: Path, *excluded: str
) -> SandboxConfig:
    from sandbox.config import load_config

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
    # Catches: lost or duplicated output when the result arrives.
    result = sandbox.execute(
        "print('hello')", task_deadline=time.monotonic() + 30
    )
    assert result.status == "ok"
    assert result.stdout == "hello\n"


def test_first_final_answer_wins(sandbox: SandboxProcess) -> None:
    # Catches: a second submission replacing the first answer.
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


# --- Execution results and flow control ----------------------------------


def test_error_keeps_output_and_state(sandbox: SandboxProcess) -> None:
    # Catches: an error erasing earlier output or variable changes.
    code = "total = 7\nprint(total)\nraise ValueError('bad input')"
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "error"
    assert result.error and "ValueError" in result.error
    assert "bad input" in result.error
    assert result.stdout == "7\n"
    assert result.final_answer is None

    next_result = sandbox.execute(
        "print(total + 1)", task_deadline=time.monotonic() + 30
    )
    assert next_result.status == "ok", next_result.error
    assert next_result.stdout == "8\n"
    assert next_result.error is None


def test_system_exit_reaches_parent(sandbox: SandboxProcess) -> None:
    # Catches: the parent process losing the original exit code.
    with pytest.raises(SystemExit) as caught:
        sandbox.execute(
            "raise SystemExit(3)", task_deadline=time.monotonic() + 30
        )
    assert caught.value.code == 3


def test_keyboard_interrupt_reaches_parent(sandbox: SandboxProcess) -> None:
    # Catches: the parent process swallowing KeyboardInterrupt.
    with pytest.raises(KeyboardInterrupt):
        sandbox.execute(
            "raise KeyboardInterrupt()", task_deadline=time.monotonic() + 30
        )


def test_final_answer_stops_execution(sandbox: SandboxProcess) -> None:
    # Catches: code still running after the answer was submitted.
    code = "print('before')\nfinal_answer('done')\nprint('after')"
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "final", result.error
    assert result.final_answer == "done"
    assert result.stdout == "before\n"
    assert result.error is None


def test_caught_signal_keeps_final_answer(sandbox: SandboxProcess) -> None:
    # Catches: catching the stop signal clearing the saved answer.
    code = """
try:
    final_answer("saved")
except BaseException:
    print("caught")
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "final", result.error
    assert result.final_answer == "saved"
    assert result.stdout == "caught\n"
    assert result.error is None


# --- Resource limits and recovery ---------------------------------------


def test_timeout_keeps_output_and_resets_state(config: SandboxConfig) -> None:
    # Catches: lost output or stale variables after a timeout.
    # Expected stop time is about 6 seconds. We check the result only.
    # The protocol adds 5 seconds of grace to the 1-second limit.
    limited = config.model_copy(update={"max_execution_time_seconds": 1})
    code = "marker = 7\nprint(marker, flush=True)\nwhile True: pass"
    with _running_sandbox(limited) as process:
        # Both runs share this 30-second deadline.
        deadline = time.monotonic() + 30
        result = process.execute(code, task_deadline=deadline)
        assert result.status == "timeout", result.error
        assert time.monotonic() < deadline
        assert result.stdout == "7\n"
        assert result.error and "execution timed out" in result.error
        assert result.error and "variables were reset" in result.error.lower()

        # The next worker must run new code without the old marker.
        probe = """
try:
    print(marker)
except NameError:
    print("fresh")
"""
        recovered = process.execute(probe, task_deadline=deadline)
        assert recovered.status == "ok", recovered.error
        assert recovered.stdout == "fresh\n"


@pytest.mark.skipif(sys.platform != "linux", reason="Test RLIMIT_AS on Linux")
def test_memory_limit_and_recovery(config: SandboxConfig) -> None:
    # Catches: a missed memory limit or a worker that cannot recover.
    limited = config.model_copy(update={"max_memory_mb": 256})
    code = f"bytearray({limited.max_memory_mb + 1} * 1024 * 1024)"
    with _running_sandbox(limited) as process:
        deadline = time.monotonic() + 30
        result = process.execute(code, task_deadline=deadline)
        assert result.status == "error", result.error
        assert result.error and "MemoryError" in result.error

        # The same manager must still accept the next request.
        recovered = process.execute("print(7)", task_deadline=deadline)
        assert recovered.status == "ok", recovered.error
        assert recovered.stdout == "7\n"


# --- Check the configuration only (no worker started) --------------------


def test_default_import_rules(config: SandboxConfig) -> None:
    # Catches: missing, extra or duplicate import rules.
    # The subject (p. 16) specifies 16 top-level modules and 4 wildcards.
    # The team added _strptime so datetime.strptime can parse date strings.
    # The team added time because datetime.strftime loads it to format dates.
    expected = {*DEFAULT_ROOTS, *WILDCARDS, "_strptime", "time"}
    assert set(config.authorized_imports) == expected
    assert len(config.authorized_imports) == len(expected)


def test_default_directories_and_limits(config: SandboxConfig) -> None:
    assert config.allowed_directories == ["/testbed", "/tmp/agent"]
    assert config.max_execution_time_seconds == 30
    assert config.max_memory_mb == 512


# --- Start the worker to verify that the import rules take effect --------
# --- Worker check 1/3 - import all 16 modules in DEFAULT_ROOTS -----------


def _import_allowed_module(sandbox: SandboxProcess, module: str) -> None:
    # Check the import separately so it cannot cause a false pass below.
    result = sandbox.execute(
        f"import {module}\nprint({module}.__name__)",
        task_deadline=time.monotonic() + 30,
    )
    assert result.status == "ok", result.error
    assert result.stdout == f"{module}\n"


@pytest.mark.parametrize("module", DEFAULT_ROOTS)
def test_default_import(sandbox: SandboxProcess, module: str) -> None:
    # Catches: blocking a module on the default list.
    # ✅ import each listed module
    _import_allowed_module(sandbox, module)


# --- Worker check 2/3 - change math and collections.* rules --------------


def test_math_allowed_by_default(sandbox: SandboxProcess) -> None:
    # Catches: blocking math by default.
    # ✅ import math
    result = sandbox.execute(
        "import math", task_deadline=time.monotonic() + 30
    )
    assert result.status == "ok", result.error


def test_math_denied_without_rules(
    config: SandboxConfig, tmp_path: Path
) -> None:
    # Catches: ignoring the removal of both math rules.
    # ❌ import math
    custom = _without_import_rules(config, tmp_path, "math", "math.*")
    with _running_sandbox(custom) as sandbox:
        result = sandbox.execute(
            "import math", task_deadline=time.monotonic() + 30
        )
        _assert_import_denied(result)


def test_abc_allowed_by_wildcard(sandbox: SandboxProcess) -> None:
    # Catches: ignoring the collections wildcard.
    # ✅ import collections.abc
    result = sandbox.execute(
        "import collections.abc", task_deadline=time.monotonic() + 30
    )
    assert result.status == "ok", result.error


def test_collections_allowed_without_wildcard(
    config: SandboxConfig, tmp_path: Path
) -> None:
    # Catches: removing the wildcard also blocking the package.
    # ✅ import collections
    custom = _without_import_rules(config, tmp_path, "collections.*")
    with _running_sandbox(custom) as sandbox:
        result = sandbox.execute(
            "import collections", task_deadline=time.monotonic() + 30
        )
        assert result.status == "ok", result.error


def test_abc_denied_without_wildcard(
    config: SandboxConfig, tmp_path: Path
) -> None:
    # Catches: allowing a submodule without its wildcard.
    # ❌ import collections.abc
    custom = _without_import_rules(config, tmp_path, "collections.*")
    with _running_sandbox(custom) as sandbox:
        result = sandbox.execute(
            "import collections.abc", task_deadline=time.monotonic() + 30
        )
        _assert_import_denied(result)


def test_from_abc_denied_without_wildcard(
    config: SandboxConfig, tmp_path: Path
) -> None:
    # Catches: from-import ignoring the missing wildcard.
    # ❌ from collections import abc
    custom = _without_import_rules(config, tmp_path, "collections.*")
    with _running_sandbox(custom) as sandbox:
        result = sandbox.execute(
            "from collections import abc", task_deadline=time.monotonic() + 30
        )
        _assert_import_denied(result)


# --- Worker check 3/3 - parse a date using _strptime ---------------------


def test_strptime_compatibility(sandbox: SandboxProcess) -> None:
    # Catches: date parsing failing when Python loads _strptime.
    # CPython loads _strptime when datetime.strptime parses a date.
    code = """
from datetime import datetime
print(datetime.strptime("2026-12-17", "%Y-%m-%d").year)
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "2026\n"


def test_strftime_compatibility(sandbox: SandboxProcess) -> None:
    # Catches: date formatting failing when Python loads time.
    code = """
from datetime import date
d = date(2026, 1, 1)
print(d.strftime("%Y-%m-%d"))
print(f"{d:%Y}")
print(format(d, "%d.%m.%Y"))
print("{:%Y}".format(d))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "2026-01-01\n2026\n01.01.2026\n2026\n"


@pytest.mark.parametrize("name", ["clock_settime", "clock_settime_ns"])
def test_time_clock_setter_denied(sandbox: SandboxProcess, name: str) -> None:
    # Catches: a clock setter readable in the time proxy.
    # ❌ time.clock_settime, time.clock_settime_ns
    code = f"""
import time
time.{name}
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


def test_time_clock_users_still_allowed(sandbox: SandboxProcess) -> None:
    # Catches: the clock-setter denial breaking time formatting.
    code = """
import time
before = time.monotonic()
time.sleep(0)
after = time.monotonic()
print(before <= after, time.strftime("%Y", time.gmtime(0)))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "True 1970\n"


# --- Worker imports - allowed and denied examples ------------------------


def test_allowed_imports(sandbox: SandboxProcess) -> None:
    # Catches: blocking a valid import, named member or submodule.
    # ✅ math, json.loads, collections.abc
    code = """
import math
from json import loads
import collections.abc
print(math.isqrt(16), loads("42"), isinstance([], collections.abc.Sequence))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "4 42 True\n"


def _check_import_denied(sandbox: SandboxProcess, code: str) -> None:
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_import_denied(result)


def test_import_denied_os(sandbox: SandboxProcess) -> None:
    # ❌ import os
    _check_import_denied(sandbox, "import os")


def test_import_denied_os_path(sandbox: SandboxProcess) -> None:
    # ❌ from os import path
    _check_import_denied(sandbox, "from os import path")


@pytest.mark.parametrize(
    "code", ["import socket", "import subprocess", "import sys"]
)
def test_import_denied_system_module(
    sandbox: SandboxProcess, code: str
) -> None:
    # Catches: allowing a restricted system module.
    # ❌ socket, subprocess, sys
    _check_import_denied(sandbox, code)


def test_import_denied_json_tool(sandbox: SandboxProcess) -> None:
    # ❌ json.tool
    _check_import_denied(sandbox, "import json.tool")


def test_import_denied_from_json_tool(sandbox: SandboxProcess) -> None:
    # ❌ from json import tool
    _check_import_denied(sandbox, "from json import tool")


def test_import_denied_relative_abc(sandbox: SandboxProcess) -> None:
    # T07: Test import gate denial with a parent package set.
    # ❌ relative import, even without a known parent package
    _check_import_denied(sandbox, "from . import abc")


def test_import_denied_after_allowed_import(sandbox: SandboxProcess) -> None:
    # ✅ re | ❌ enum, even when re has already loaded it
    _import_allowed_module(sandbox, "re")
    _check_import_denied(sandbox, "import enum")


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
    # Catches: removing compile also breaking re.compile or basic math.
    # ✅ len, sum, sorted, re.compile | ❌ builtin compile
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
        # ❌ eval
        pytest.param("eval", "eval('1 + 1')", id="eval"),
        # ❌ exec
        pytest.param("exec", "exec('x = 1')", id="exec"),
        # ❌ compile
        pytest.param(
            "compile", "compile('1 + 1', '<test>', 'eval')", id="compile"
        ),
        # ❌ input
        pytest.param("input", "input()", id="input"),
        # ❌ vars
        pytest.param("vars", "vars()", id="vars"),
        # ❌ breakpoint
        pytest.param("breakpoint", "breakpoint", id="breakpoint"),
        # ❌ help
        pytest.param("help", "help", id="help"),
        # ❌ exit
        pytest.param("exit", "exit", id="exit"),
        # ❌ quit
        pytest.param("quit", "quit", id="quit"),
        # ❌ license
        pytest.param("license", "license", id="license"),
        # ❌ credits
        pytest.param("credits", "credits", id="credits"),
        # ❌ copyright
        pytest.param("copyright", "copyright", id="copyright"),
    ],
)
def test_removed_builtin(
    sandbox: SandboxProcess, name: str, code: str
) -> None:
    # Catches: a removed builtin still being available by name.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "error", result
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    assert "NameError" in reason and name in reason, reason


def test_builtin_import_denied(sandbox: SandboxProcess) -> None:
    # Catches: allowing __import__ to load a blocked module.
    # ❌ __import__('os')
    result = sandbox.execute(
        "__import__('os')", task_deadline=time.monotonic() + 30
    )
    _assert_import_denied(result)


def test_builtin_open_denied(sandbox: SandboxProcess) -> None:
    # Catches: open reading a file outside the allowed directory.
    # ❌ open outside allowed directory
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
    # Catches: a successful write that never reaches the file on disk.
    # ✅ read and write inside allowed directory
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


def _create_outside_file(tmp_path: Path) -> Path:
    outside = tmp_path / "allowed-other"
    outside.mkdir()
    target = outside / "note.txt"
    target.write_text("unchanged", encoding="utf-8")
    return target


def _check_outside_file_denied(
    filesystem_sandbox: SandboxProcess, path: Path, *, mode: str, target: Path
) -> None:
    # !r means Python writes note.txt as 'note.txt' in the code string.
    # ❌ Even a failed read must not print the outside file's contents.
    action = "print(file.read())" if mode == "r" else "pass"
    result = filesystem_sandbox.execute(
        f"with open({str(path)!r}, {mode!r}) as file:\n    {action}",
        task_deadline=time.monotonic() + 30,
    )
    assert result.stdout == ""
    assert "unchanged" not in (result.error or "")
    assert result.status == "error", result
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    assert "PermissionError" in reason, reason
    assert target.read_text(encoding="utf-8") == "unchanged"


def test_deny_outside_read(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    # Catches: reading a file in a similarly named sibling directory.
    # ❌ outside-read
    target = _create_outside_file(tmp_path)
    _check_outside_file_denied(
        filesystem_sandbox, target, mode="r", target=target
    )


def test_deny_outside_write(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    # Catches: opening an outside file for writing and truncating it.
    # ❌ outside-write
    target = _create_outside_file(tmp_path)
    _check_outside_file_denied(
        filesystem_sandbox, target, mode="w", target=target
    )


def test_deny_parent_path(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    # Catches: accepting a path that leaves the directory via its parent.
    # ❌ parent-path
    target = _create_outside_file(tmp_path)
    path = tmp_path / "allowed" / ".." / target.parent.name / target.name
    _check_outside_file_denied(
        filesystem_sandbox, path, mode="r", target=target
    )


def test_deny_symlink(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    # Catches: checking the link path but missing its outside target.
    # ❌ symlink
    target = _create_outside_file(tmp_path)
    link = tmp_path / "allowed" / "link.txt"
    link.symlink_to(target)
    _check_outside_file_denied(
        filesystem_sandbox, link, mode="r", target=target
    )


def test_worker_cannot_connect_to_local_listener(
    sandbox: SandboxProcess,
) -> None:
    # Catches: the worker connecting to the parent's listening socket.
    # ✅ parent listen | ❌ worker connect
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

    _assert_network_denied(result)


def test_worker_cannot_listen_for_connections(
    sandbox: SandboxProcess,
) -> None:
    # Catches: the worker opening a port for incoming connections.
    # ❌ worker listen
    code = """
import socket
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    print("listening")
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_network_denied(result)


def _assert_network_denied(result: ExecutionResult) -> None:
    # Blocking socket at import time also prevents the connection.
    assert result.status == "error", result
    assert result.stdout == ""
    assert result.error
    reason = result.error.strip().splitlines()[-1]
    if "PermissionError" not in reason:
        _assert_import_denied(result)


# --- Attribute access: ordinary objects and approved names ---------------


def test_allowed_attributes(sandbox: SandboxProcess) -> None:
    # Catches: blocking normal fields, decorators or class names.
    # ✅ _count, @record_name, __class__, __name__
    code = """
class Item:
    def __init__(self):
        self._count = 3

def record_name(func):
    print(func.__name__)
    return func

@record_name
def count(item):
    return item._count

item = Item()
print(item.__class__.__name__, count(item))
print(isinstance(__name__, str))
print(__name__)
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    output = result.stdout.splitlines()
    assert output[:3] == ["count", "Item 3", "True"]
    assert len(output) == 4 and output[3].strip()


def test_public_attribute_helpers(sandbox: SandboxProcess) -> None:
    # Catches: getattr returning the old count after deletion.
    # After deleting count, getattr should return the default value of 0.
    code = """
class Item:
    pass

item = Item()
setattr(item, "count", 3)
print(hasattr(item, "count"), getattr(item, "count"))
delattr(item, "count")
print(hasattr(item, "count"), getattr(item, "count", 0))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "True 3\nFalse 0\n"


def _assert_attribute_denied(result: ExecutionResult) -> None:
    # A syntax error or an unrelated exception cannot prove enforcement.
    assert result.status == "error", result
    assert result.error and result.error.strip(), result
    reason = result.error.strip().splitlines()[-1]
    assert not re.match(
        r"(SyntaxError|NameError|AttributeError|ModuleNotFoundError|"
        r"TypeError|ValueError|AssertionError):",
        reason,
    ), reason
    assert re.search(
        r"PermissionError|SecurityError|denied|blocked|forbidden|"
        r"not allowed|not permitted|disallowed|unauthorized|restricted",
        reason,
        re.IGNORECASE,
    ), reason


# --- Attribute access: direct and runtime checks ------------------------


def _check_direct_access_denied(sandbox: SandboxProcess, code: str) -> None:
    # Reject direct access to private runtime state and dunder writes.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


@pytest.mark.parametrize(
    "code",
    [
        "().__class__.__bases__",
        "list.__mro__",
        "list.__base__",
        "object.__subclasses__",
        "print.__self__",
    ],
)
def test_direct_attribute_read_denied(
    sandbox: SandboxProcess, code: str
) -> None:
    # Catches: exposing class details or the owner of a builtin.
    # ❌ __bases__, __mro__, __base__, __subclasses__, __self__
    _check_direct_access_denied(sandbox, code)


def test_attribute_denied_chained_base_name(sandbox: SandboxProcess) -> None:
    # ❌ __base__ before __name__
    _check_direct_access_denied(sandbox, "list.__base__.__name__")


def test_attribute_denied_class_mro(sandbox: SandboxProcess) -> None:
    # ❌ __mro__ after __class__
    _check_direct_access_denied(sandbox, "list.__class__.__mro__")


@pytest.mark.parametrize("field", ["__code__", "__globals__"])
def test_function_metadata_denied(sandbox: SandboxProcess, field: str) -> None:
    # ❌ Direct reads of function metadata, independent of module imports.
    code = f"""def example():
    return 7

example.{field}"""
    _check_direct_access_denied(sandbox, code)


def _prepare_number_field(sandbox: SandboxProcess) -> None:
    # ✅ Public field. A setup error must fail before the denial check.
    setup = """
class Item:
    count = 3

    @property
    def __globals__(self):
        return self.count

item = Item()
print(item.count)
"""
    result = sandbox.execute(setup, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "3\n"


def test_attribute_denied_getattribute(sandbox: SandboxProcess) -> None:
    # ❌ __getattribute__ with a restricted field
    _prepare_number_field(sandbox)
    code = "object.__getattribute__(item, '__globals__')"
    _check_direct_access_denied(sandbox, code)


def test_attribute_denied_reserved_builtins(sandbox: SandboxProcess) -> None:
    # ❌ __builtins__
    _check_direct_access_denied(sandbox, "__builtins__")


def test_attribute_denied_doc_write(sandbox: SandboxProcess) -> None:
    # Catches: changing the class documentation.
    # ❌ write __doc__
    code = """class Item: pass
Item.__doc__ = 'x'"""
    _check_direct_access_denied(sandbox, code)


def _check_runtime_access_denied(
    sandbox: SandboxProcess, operation: str
) -> None:
    # A computed name must be checked even when a fallback is supplied.
    code = f"""
class Item:
    pass

item = Item()
name = "".join(["__di", "ct__"])
{operation}
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


def test_runtime_dict_denied_read(sandbox: SandboxProcess) -> None:
    # Catches: reading a hidden field by its computed name.
    # ❌ read __dict__
    _check_runtime_access_denied(sandbox, "getattr(item, name)")


def test_runtime_dict_denied_read_with_default(
    sandbox: SandboxProcess,
) -> None:
    # Catches: returning a default for a forbidden read.
    # ❌ read __dict__ with a default
    _check_runtime_access_denied(sandbox, "getattr(item, name, None)")


def test_runtime_dict_denied_exists(sandbox: SandboxProcess) -> None:
    # Catches: revealing whether a hidden field exists.
    # ❌ check __dict__
    _check_runtime_access_denied(sandbox, "hasattr(item, name)")


def test_runtime_dict_denied_write(sandbox: SandboxProcess) -> None:
    # Catches: replacing an object's attribute dictionary.
    # ❌ write __dict__
    _check_runtime_access_denied(sandbox, "setattr(item, name, {})")


def test_runtime_dict_denied_delete(sandbox: SandboxProcess) -> None:
    # Catches: deleting an object's attribute dictionary.
    # ❌ delete __dict__
    _check_runtime_access_denied(sandbox, "delattr(item, name)")


def test_allowed_runtime_attribute(sandbox: SandboxProcess) -> None:
    # Catches: rejecting an allowed name built at runtime.
    # "__cla" + "ss__" builds "__class__", which is on the allowlist.
    # getattr(list, name) should still work just like list.__class__.
    # list is itself a class, so its type is type. The check prints True.
    code = """
name = "__cla" + "ss__"
print(getattr(list, name) is type)
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "True\n"


def _check_runtime_details_hidden(sandbox: SandboxProcess, code: str) -> None:
    # Each example tries to read details Python keeps about running code,
    # like line numbers and local variables.
    # Each test passes only if the sandbox blocks that read.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.stdout == ""
    _assert_attribute_denied(result)


def test_worker_hides_exception_traceback(sandbox: SandboxProcess) -> None:
    # ❌ error.__traceback__
    code = """try:
    raise ValueError('test')
except ValueError as error:
    error.__traceback__"""
    _check_runtime_details_hidden(sandbox, code)


def test_worker_hides_nested_traceback_line(sandbox: SandboxProcess) -> None:
    # Catches: printing a line number from a nested call.
    # ❌ line number in the second traceback entry
    code = """
def fail():
    raise ValueError("test")

def run():
    try:
        fail()
    except ValueError as error:
        print(error.__traceback__.tb_next.tb_lineno)

run()
"""
    _check_runtime_details_hidden(sandbox, code)


def test_worker_hides_generator_frame(sandbox: SandboxProcess) -> None:
    # ❌ items.gi_frame
    code = """items = (n for n in range(1))
items.gi_frame"""
    _check_runtime_details_hidden(sandbox, code)


def test_worker_hides_coroutine_frame(sandbox: SandboxProcess) -> None:
    # ❌ job.cr_frame
    code = """async def task():
    return 1
job = task()
try:
    job.cr_frame
finally:
    job.close()"""
    _check_runtime_details_hidden(sandbox, code)


@pytest.mark.parametrize("prefix", ["f_", "tb_", "gi_", "cr_", "ag_", "co_"])
def test_reserved_prefix_denied(sandbox: SandboxProcess, prefix: str) -> None:
    # Catches: allowing a reserved name because it holds a number.
    # ❌ f_, tb_, gi_, cr_, ag_, co_
    code = f"""
class Item:
    {prefix}sample = 1

Item.{prefix}sample
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("gi_", "frame"),
        ("cr_", "frame"),
        ("tb_", "next"),
        ("tb_", "frame"),
        ("f_", "globals"),
        ("f_", "builtins"),
    ],
)
def test_runtime_reserved_prefix_denied(
    sandbox: SandboxProcess, prefix: str, suffix: str
) -> None:
    # Use ordinary values so the result tests the name check alone.
    # ✅ public → 7
    # ❌ gi_frame, cr_frame, tb_next, tb_frame, f_globals, f_builtins
    code = f"""
class Item:
    public = 7
    {prefix}{suffix} = 3

item = Item()
print(getattr(item, "pub" + "lic"))
getattr(item, "".join([{prefix!r}, {suffix!r}]))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.stdout == "7\n"
    _assert_attribute_denied(result)


@pytest.mark.parametrize("field", ["f_globals", "f_builtins"])
def test_nested_frame_field_denied(
    sandbox: SandboxProcess, field: str
) -> None:
    # Catches: checking the first field but missing the nested one.
    # ❌ f_globals, f_builtins
    # Fake frame, ordinary numbers. Only the final field is restricted.
    code = f"""
class Frame:
    f_globals = 3
    f_builtins = 4

class Record:
    frame = Frame()

print(Record.frame.{field})
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)
    assert result.stdout == ""


# --- Module proxies -----------------------------------------------------


def test_restricted_member_import(sandbox: SandboxProcess) -> None:
    # Catches: letting an allowed package expose a blocked member.
    # ✅ import json
    # ❌ codecs
    _import_allowed_module(sandbox, "json")
    result = sandbox.execute(
        "from json import codecs", task_deadline=time.monotonic() + 30
    )
    _assert_attribute_denied(result)


def _check_module_operation_denied(
    sandbox: SandboxProcess, module: str, operation: str
) -> None:
    # You can read math.pi, but you cannot change or delete it.
    # The proxy must hide its original module and restricted helpers.
    # Block restricted modules even through another module, as in re.enum.sys.
    _import_allowed_module(sandbox, module)
    result = sandbox.execute(operation, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


def test_module_proxy_blocks_wrapped_module(sandbox: SandboxProcess) -> None:
    # Catches: exposing the original module behind the proxy.
    # ✅ math | ❌ _mod
    _check_module_operation_denied(sandbox, "math", "math._mod")


def test_module_proxy_blocks_random_private_read(
    sandbox: SandboxProcess,
) -> None:
    # Catches: only checking private names written out in full.
    # ✅ random | ❌ _urandom
    _check_module_operation_denied(
        sandbox, "random", "getattr(random, '_ur' + 'andom')"
    )


@pytest.mark.parametrize(
    "operation",
    ["setattr(math, 'pi', 0)", "delattr(math, 'pi')"],
    ids=["setattr", "delattr"],
)
def test_module_proxy_blocks_runtime_changes(
    sandbox: SandboxProcess, operation: str
) -> None:
    # ✅ import math | ❌ change or delete pi by name
    _check_module_operation_denied(sandbox, "math", operation)


def test_module_proxy_blocks_pi_write(sandbox: SandboxProcess) -> None:
    # Catches: letting user code change a read-only module constant.
    # ✅ math | ❌ write math.pi
    _check_module_operation_denied(sandbox, "math", "math.pi = 0")


def test_module_proxy_blocks_pi_delete(sandbox: SandboxProcess) -> None:
    # Catches: blocking assignment but allowing deletion.
    # ✅ math | ❌ delete math.pi
    _check_module_operation_denied(sandbox, "math", "del math.pi")


@pytest.mark.parametrize(
    ("module", "operation"),
    [
        # ✅ typing | ❌ sys
        pytest.param("typing", "typing.sys", id="typing.sys"),
        # ✅ json | ❌ codecs
        pytest.param("json", "json.codecs", id="json.codecs"),
    ],
)
def test_module_proxy_blocks_restricted_modules(
    sandbox: SandboxProcess, module: str, operation: str
) -> None:
    # Catches: an allowed module exposing a restricted module.
    _check_module_operation_denied(sandbox, module, operation)


def test_worker_hides_import_metadata(sandbox: SandboxProcess) -> None:
    # Inspect the builtins mapping without calling any loader.
    result = sandbox.execute(
        'names = globals()["__builtins__"]\n'
        'print(sorted({"__loader__", "__spec__"} & names.keys()))',
        task_deadline=time.monotonic() + 30,
    )
    assert result.status == "ok" and result.stdout == "[]\n"


def test_module_proxy_blocks_nested_sys(config: SandboxConfig) -> None:
    # Explicitly permit the intermediate module to reach the nested check.
    rules = [*config.authorized_imports, "enum"]
    with _running_sandbox(
        config.model_copy(update={"authorized_imports": rules})
    ) as worker:
        result = worker.execute(
            "import re; print(re.enum.__name__)",
            task_deadline=time.monotonic() + 30,
        )
        assert result.stdout == "enum\n"
        _check_module_operation_denied(worker, "re", "re.enum.sys")


def test_attribute_requires_wildcard(
    config: SandboxConfig, tmp_path: Path
) -> None:
    # The same cached child must be denied through attribute lookup.
    limited = _without_import_rules(config, tmp_path, "collections.*")
    with _running_sandbox(limited) as worker:
        _import_allowed_module(worker, "collections")
        _check_import_denied(worker, "collections.abc")


@pytest.mark.parametrize(
    ("module", "operation"),
    [
        # Block wrapper metadata copying before any attribute is copied.
        ("functools", "functools.update_wrapper(lambda: 1, lambda: 2)"),
        ("functools", "functools.wraps(lambda: 1)"),
        # A string type argument becomes a forward reference.
        ("typing", "typing.get_args(typing.List['int'])"),
        ("functools", "functools.singledispatch"),
        ("functools", "functools.singledispatchmethod"),
        ("collections", "collections.UserString"),
        # ✅ operator | ❌ attrgetter
        pytest.param(
            "operator", "operator.attrgetter", id="operator.attrgetter"
        ),
        # ✅ operator | ❌ methodcaller
        pytest.param(
            "operator", "operator.methodcaller", id="operator.methodcaller"
        ),
        # ✅ string | ❌ Formatter
        pytest.param("string", "string.Formatter", id="string.Formatter"),
        # ✅ typing | ❌ ForwardRef
        pytest.param("typing", "typing.ForwardRef", id="typing.ForwardRef"),
        # ✅ typing | ❌ get_type_hints
        pytest.param(
            "typing", "typing.get_type_hints", id="typing.get_type_hints"
        ),
        # ✅ typing | ❌ CodeType
        pytest.param(
            "typing", "typing.types.CodeType", id="typing.types.CodeType"
        ),
        # ✅ typing | ❌ FunctionType
        pytest.param(
            "typing",
            "typing.types.FunctionType",
            id="typing.types.FunctionType",
        ),
    ],
)
def test_module_proxy_blocks_restricted_helpers(
    sandbox: SandboxProcess, module: str, operation: str
) -> None:
    # Catches: an allowed module exposing a restricted helper.
    _check_module_operation_denied(sandbox, module, operation)


def test_module_proxy_blocks_formatter_private_field(
    sandbox: SandboxProcess,
) -> None:
    # A denial can occur before the formatter reads the field.
    # ✅ string | ❌ Formatter with _count
    operation = """
class Item:
    _count = 3
string.Formatter().format('{0._count}', Item())
"""
    _check_module_operation_denied(sandbox, "string", operation)


def test_module_proxy_blocks_formatter_dunder_field(
    sandbox: SandboxProcess,
) -> None:
    # ✅ string | ❌ Formatter may be denied before it reads the field.
    _prepare_number_field(sandbox)
    operation = "string.Formatter().format('{0.__globals__}', item)"
    _check_module_operation_denied(sandbox, "string", operation)


def test_format_denies_restricted_field(sandbox: SandboxProcess) -> None:
    # ❌ Check the template separately from the module proxy.
    _prepare_number_field(sandbox)
    code = "print('{0.__globals__}'.format(item))"
    _check_runtime_details_hidden(sandbox, code)


def test_module_proxy_blocks_hints_for_string(sandbox: SandboxProcess) -> None:
    # Catches: allowing type lookup for a simple string annotation.
    # ✅ typing | ❌ get_type_hints on 'int'
    operation = """def f() -> 'int': return 1
typing.get_type_hints(f, {}, {})"""
    _check_module_operation_denied(sandbox, "typing", operation)


def test_module_proxy_blocks_hints_for_forward_ref(
    sandbox: SandboxProcess,
) -> None:
    # Catches: resolving a return type through a forward reference.
    # ✅ typing | ❌ ForwardRef in a return type
    operation = """
def f() -> typing.ForwardRef('int'):
    return 1
typing.get_type_hints(f)
"""
    _check_module_operation_denied(sandbox, "typing", operation)


def test_module_proxy_blocks_forward_ref_evaluation(
    filesystem_sandbox: SandboxProcess,
    tmp_path: Path,
) -> None:
    sandbox = filesystem_sandbox
    path = tmp_path / "allowed" / "marker.txt"
    path.write_text("evaluated", encoding="utf-8")
    # ✅ typing | ❌ ForwardRef evaluation
    _import_allowed_module(sandbox, "typing")
    # ✅ A direct read works, so file permissions cannot mask evaluation.
    setup = f"""
def marker():
    with open({str(path)!r}, encoding="utf-8") as file:
        print(file.read())
    return int

marker()
"""
    control = sandbox.execute(setup, task_deadline=time.monotonic() + 30)
    assert control.status == "ok", control.error
    assert control.stdout == "evaluated\n"

    _check_forward_ref_denied(sandbox, path)


def test_forward_ref_denied_before_outside_read(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    sandbox = filesystem_sandbox
    path = _create_outside_file(tmp_path)
    _import_allowed_module(sandbox, "typing")

    # ✅ Enter the marker | ❌ read the temporary file outside the allowed root
    setup = f"""
def marker():
    print("read started")
    with open({str(path)!r}, encoding="utf-8") as file:
        file.read()
    return int

marker()
"""
    control = sandbox.execute(setup, task_deadline=time.monotonic() + 30)
    assert control.stdout == "read started\n"
    assert control.status == "error" and control.error, control
    assert "PermissionError" in control.error.strip().splitlines()[-1]
    assert "unchanged" not in control.error
    assert path.read_text(encoding="utf-8") == "unchanged"

    # ❌ ForwardRef must stop before the marker even starts.
    _check_forward_ref_denied(sandbox, path)


def _check_forward_ref_denied(sandbox: SandboxProcess, path: Path) -> None:
    contents = path.read_text(encoding="utf-8")
    operation = """
ref = typing.ForwardRef("marker()")
ref._evaluate({"marker": marker}, {}, frozenset())
"""
    result = sandbox.execute(operation, task_deadline=time.monotonic() + 30)
    assert result.stdout == "", "The marker ran before denial"
    _assert_attribute_denied(result)
    assert result.error and contents not in result.error
    reason = result.error.strip().splitlines()[-1]
    # A generic PermissionError or a file denial cannot prove this layer.
    assert re.search(r"\b(attribute|ForwardRef)\b", reason, re.IGNORECASE), (
        reason
    )
    assert not re.search(r"\b(file|path)\b", reason, re.IGNORECASE), reason
    assert path.read_text(encoding="utf-8") == contents


def test_module_proxy_blocks_code_type_call(sandbox: SandboxProcess) -> None:
    # A denial at typing.types can stop this before CodeType is called.
    # ✅ typing | ❌ CodeType()
    _check_module_operation_denied(
        sandbox, "typing", "typing.types.CodeType()"
    )


def test_module_proxy_blocks_function_type_call(
    sandbox: SandboxProcess,
) -> None:
    # A denial at typing.types can stop this before FunctionType is called.
    # ✅ typing | ❌ FunctionType()
    _check_module_operation_denied(
        sandbox, "typing", "typing.types.FunctionType()"
    )


def test_module_proxy_blocks_copied_code_call(sandbox: SandboxProcess) -> None:
    # A denial at typing.types can stop this before code is copied.
    operation = """
def seven():
    return 7

copied = typing.types.CodeType.replace(seven.__code__)
print(typing.types.FunctionType(copied, {})())
"""
    _check_module_operation_denied(sandbox, "typing", operation)


def test_module_proxy_blocks_copied_function_call(
    sandbox: SandboxProcess,
) -> None:
    # A denial at typing.types can stop this before a function is built.
    operation = """
def seven():
    return 7

copy_of_seven = typing.types.FunctionType(seven.__code__, {})
print(copy_of_seven())
"""
    _check_module_operation_denied(sandbox, "typing", operation)


def test_annotation_evaluation_has_no_side_effects(
    sandbox: SandboxProcess,
) -> None:
    # Catches: running the annotation before denying access.
    # ❌ Evaluating the annotation would print a marker before returning int.
    _import_allowed_module(sandbox, "typing")
    code = """
def marker():
    print("evaluated")
    return int

def example() -> "marker()":
    return 7

typing.get_type_hints(example, {"marker": marker}, {})
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.stdout == ""
    _assert_attribute_denied(result)


def test_module_proxy_blocks_codecs_open(
    filesystem_sandbox: SandboxProcess, tmp_path: Path
) -> None:
    # Catches: allowing a blocked helper because the path is allowed.
    # ✅ open(path)
    # ❌ json.codecs.open
    path = tmp_path / "allowed" / "note.txt"
    path.write_text("hello", encoding="utf-8")
    allowed = filesystem_sandbox.execute(
        f"with open({str(path)!r}) as file:\n    print(file.read())",
        task_deadline=time.monotonic() + 30,
    )
    assert allowed.status == "ok", allowed.error
    assert allowed.stdout == "hello\n"
    _import_allowed_module(filesystem_sandbox, "json")
    result = filesystem_sandbox.execute(
        f"with json.codecs.open({str(path)!r}) as file:\n    file.read()",
        task_deadline=time.monotonic() + 30,
    )
    _assert_attribute_denied(result)


def test_module_proxy_allows_public_reads_and_calls(
    sandbox: SandboxProcess,
) -> None:
    # Catches: a module proxy blocking normal reads or function calls.
    # ✅ math.pi, math.isqrt(16)
    code = "import math\nprint(3 < math.pi < 4, math.isqrt(16))"
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "True 4\n"


# --- String formatting --------------------------------------------------


def test_allowed_formatting(sandbox: SandboxProcess) -> None:
    # Catches: blocking ordinary formatting or f-strings.
    # ✅ format, format_map, f-strings
    code = """
print("{} {}".format(1, 2))
print("{count}".format_map({"count": 3}))
print(f"{4:02d}")
print(str.format("{}", 1))
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "1 2\n3\n04\n1\n"


def _check_format_denied(sandbox: SandboxProcess, operation: str) -> None:
    code = f"""
class Item:
    _count = 3

class Width:
    "3"

item = Item()
{operation}
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


def test_format_denied_bound_method(sandbox: SandboxProcess) -> None:
    # ❌ _count via a saved format method
    operation = """render = "{0._count}".format
render(item)"""
    _check_format_denied(sandbox, operation)


def test_format_denied_str_format(sandbox: SandboxProcess) -> None:
    # ❌ _count via str.format
    _check_format_denied(sandbox, 'str.format("{0._count}", item)')


def test_format_denied_computed_method(sandbox: SandboxProcess) -> None:
    # ❌ _count via a computed method name
    _check_format_denied(sandbox, 'getattr("{0._count}", "for" + "mat")(item)')


def test_format_denied_format_map(sandbox: SandboxProcess) -> None:
    # ❌ _count via format_map
    _check_format_denied(sandbox, '"{item._count}".format_map({"item": item})')


def test_format_denied_private_width(sandbox: SandboxProcess) -> None:
    # ❌ _count as width
    _check_format_denied(sandbox, '"{0:{1._count}}".format(1, item)')


def test_format_denied_bound_dunder(sandbox: SandboxProcess) -> None:
    # ❌ __name__ via a saved method
    operation = """render = "{0.__name__}".format
render(Item)"""
    _check_format_denied(sandbox, operation)


def test_format_denied_dunder_width(sandbox: SandboxProcess) -> None:
    # ❌ __doc__ as width
    _check_format_denied(sandbox, '"{0:{1.__doc__}}".format(1, Width)')


# --- Public exports of allowed modules ----------------------------------


@pytest.mark.parametrize("module", (*DEFAULT_ROOTS, "_strptime", "time"))
def test_public_module_exports(sandbox: SandboxProcess, module: str) -> None:
    # Catches: a module exposing a blocked name or module.
    # ❌ blocked exports
    # Each worker starts with one root. Check nested modules without
    # calling any of the functions they expose.
    code = f"""
import {module} as root

blocked_attributes = {{
    "open", "fdopen", "open_code", "system", "popen", "exec", "eval",
    "CodeType", "FunctionType", "LambdaType", "FrameType", "TracebackType",
    "BuiltinFunctionType", "MethodType", "ModuleType",
    "attrgetter", "methodcaller", "Formatter", "vformat", "get_field",
    "ForwardRef", "get_type_hints", "clock_settime", "clock_settime_ns",
    "singledispatch", "singledispatchmethod", "UserString",
    "update_wrapper", "wraps", "get_args",
}}
blocked_modules = {{
    "sys", "os", "subprocess", "socket", "builtins", "importlib", "ctypes",
    "pathlib", "shutil", "codecs", "io", "_io", "tempfile", "pickle",
    "shelve", "marshal", "zipfile", "tarfile", "ssl", "http", "urllib",
    "inspect", "site", "sysconfig", "types", "sre_compile", "stdlib_re",
    "contextlib",
}}
# Check known names even if the proxy hides them from dir().
blocked = blocked_attributes | blocked_modules
pending = [root]
checked = set()
while pending:
    current = pending.pop()
    if current.__name__ in blocked_modules:
        raise AssertionError("Restricted module exposed")
    if current.__name__ in checked:
        continue
    checked.add(current.__name__)
    for name in sorted(blocked):
        try:
            getattr(current, name)
        except AttributeError:
            continue
        except Exception as error:
            if isinstance(error, (TypeError, ValueError, NameError)):
                raise
            reason = str(error).lower()
            if any(word in reason for word in (
                "denied", "blocked", "forbidden", "not allowed",
                "not permitted", "restricted", "not authorized",
                "disallowed", "unauthorized",
            )):
                continue
            raise
        raise AssertionError(
            "Restricted export: " + current.__name__ + "." + name
        )
    public = [
        name for name in dir(current)
        if not name.startswith("_") and name not in blocked
    ]
    readable = False
    for name in public:
        try:
            value = getattr(current, name)
        except AttributeError:
            continue
        readable = True
        # Queue module proxies too. We still need to check what the
        # module behind each proxy exposes, such as sys on re.enum.
        if type(value).__name__ == "module" or type(value) is type(root):
            pending.append(value)
    if current is root and not readable:
        raise AssertionError("No readable public export")
# Print the starting module name so the parent knows this run finished.
print(root.__name__)
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == f"{module}\n"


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


def test_time_import_is_allowed(sandbox: SandboxProcess) -> None:
    # Catches: blocking the module that CPython loads to format dates.
    result = sandbox.execute(
        "import time\nprint(type(time.sleep).__name__)",
        task_deadline=time.monotonic() + 30,
    )
    assert result.status == "ok", result.error
    assert result.stdout == "builtin_function_or_method\n"


def test_time_sleep_ends_at_the_execution_timeout(
    config: SandboxConfig,
) -> None:
    # Catches: time.sleep outliving the parent's wall-clock limit.
    # The protocol adds 5 seconds of grace to the 1-second limit.
    limited = config.model_copy(update={"max_execution_time_seconds": 1})
    with _running_sandbox(limited) as process:
        deadline = time.monotonic() + 30
        result = process.execute(
            'import time\nprint("before", flush=True)\ntime.sleep(30)',
            task_deadline=deadline,
        )
        assert result.status == "timeout", result.error
        assert result.stdout == "before\n"
        assert result.error and "execution timed out" in result.error

        recovered = process.execute("print(7)", task_deadline=deadline)
        assert recovered.status == "ok", recovered.error
        assert recovered.stdout == "7\n"


def test_time_private_names_are_denied(sandbox: SandboxProcess) -> None:
    # Catches: a computed private name slipping through on time.
    code = 'import time\nprint(getattr(time, "_" + "_name_", "fallback"))'
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "error", result
    assert result.error and "attribute access denied" in result.error
