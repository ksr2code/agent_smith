"""T06 sandbox checks through the public process API."""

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


# --- Execution results and flow control ----------------------------------


def test_error_keeps_output_and_state(sandbox: SandboxProcess) -> None:
    # An ordinary error must preserve earlier output and variable changes.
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
    # The parent process must receive the original exit code.
    with pytest.raises(SystemExit) as caught:
        sandbox.execute(
            "raise SystemExit(3)", task_deadline=time.monotonic() + 30
        )
    assert caught.value.code == 3


def test_keyboard_interrupt_reaches_parent(sandbox: SandboxProcess) -> None:
    # The parent process must raise KeyboardInterrupt.
    with pytest.raises(KeyboardInterrupt):
        sandbox.execute(
            "raise KeyboardInterrupt()", task_deadline=time.monotonic() + 30
        )


def test_final_answer_stops_execution(sandbox: SandboxProcess) -> None:
    # Only output printed before the answer should reach the parent process.
    code = "print('before')\nfinal_answer('done')\nprint('after')"
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "final", result.error
    assert result.final_answer == "done"
    assert result.stdout == "before\n"
    assert result.error is None


def test_caught_signal_keeps_final_answer(sandbox: SandboxProcess) -> None:
    # Catching the signal must leave the submitted answer intact.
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
    # The parent should stop the loop after about 6 seconds.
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
    # A single oversized allocation must raise MemoryError in the worker.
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
    # Check all 21 rules for missing, extra or duplicate entries.
    # The subject (p. 16) specifies 16 top-level modules and 4 wildcards.
    # The team added _strptime so datetime.strptime can parse date strings.
    expected = {*DEFAULT_ROOTS, *WILDCARDS, "_strptime"}
    assert set(config.authorized_imports) == expected
    assert len(config.authorized_imports) == len(expected)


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
    # Verify the worker can import and use each top-level module.
    _import_allowed_module(sandbox, module)


# --- Worker check 2/3 - change math and collections.* rules --------------


@pytest.mark.parametrize(
    ("config", "code", "allowed"),
    [
        pytest.param((), "import math", True, id="default-math"),  # ✅ math
        # ❌ math
        pytest.param(
            ("math", "math.*"), "import math", False, id="removed-math"
        ),
        # ✅ collections.abc
        pytest.param((), "import collections.abc", True, id="wildcard"),
        # ✅ collections
        pytest.param(
            ("collections.*",), "import collections", True, id="root-only"
        ),
        # ❌ collections.abc
        pytest.param(
            ("collections.*",),
            "import collections.abc",
            False,
            id="no-wildcard",
        ),
        # ❌ from collections import abc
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


@pytest.mark.parametrize(
    "code",
    [
        # Cached modules must still obey the allowlist.
        # ❌ cached os
        "import os",
        "from os import path",
        # Deny access to network, process and interpreter APIs.
        # ❌ socket, subprocess, sys
        "import socket",
        "import subprocess",
        "import sys",
        # The json rule allows the package only, not json.tool.
        # ✅ json | ❌ json.tool
        "import json.tool",
        "from json import tool",
        # Reject relative imports even when the target is allowed.
        # ❌ relative import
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
        ("eval", "eval('1 + 1')"),  # ❌ eval
        ("exec", "exec('x = 1')"),  # ❌ exec
        ("compile", "compile('1 + 1', '<test>', 'eval')"),  # ❌ compile
        ("input", "input()"),  # ❌ input
        ("vars", "vars()"),  # ❌ vars
        # Check names without launching a debugger or interactive help.
        ("breakpoint", "breakpoint"),  # ❌ breakpoint
        ("help", "help"),  # ❌ help
        ("exit", "exit"),  # ❌ exit
        ("quit", "quit"),  # ❌ quit
        ("license", "license"),  # ❌ license
        ("credits", "credits"),  # ❌ credits
        ("copyright", "copyright"),  # ❌ copyright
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
    # ❌ __import__('os')
    result = sandbox.execute(
        "__import__('os')", task_deadline=time.monotonic() + 30
    )
    _assert_import_denied(result)


def test_builtin_open_denied(sandbox: SandboxProcess) -> None:
    # Reject paths outside the allowed directories before reading any data.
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
    # Verify both the guest read and the actual file written to disk.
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


@pytest.mark.parametrize(
    "access", ["outside-read", "outside-write", "parent-path", "symlink"]
)
def test_file_access_outside_allowed_directory_is_denied(
    filesystem_sandbox: SandboxProcess, tmp_path: Path, access: str
) -> None:
    # Every case targets the same file outside the allowed directory.
    # ❌ outside read, outside write, parent path, symlink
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


def test_worker_cannot_connect_to_local_listener(
    sandbox: SandboxProcess,
) -> None:
    # A default worker must fail before it connects to a listening socket.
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
    # The worker must not be able to listen for incoming connections.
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
    # Preserve ordinary class fields, decorators and approved metadata.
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


@pytest.mark.parametrize(
    "code",
    [
        # ❌ __bases__
        pytest.param("().__class__.__bases__", id="class-bases"),
        # ❌ __mro__
        pytest.param("list.__mro__", id="method-resolution-order"),
        pytest.param("list.__base__", id="parent-class"),  # ❌ __base__
        # ❌ __subclasses__
        pytest.param("object.__subclasses__", id="subclass-lookup"),
        pytest.param("print.__self__", id="builtin-owner"),  # ❌ __self__
        # ❌ __base__
        pytest.param("list.__base__.__name__", id="chained-read"),
        # ❌ restricted attribute after an allowed class lookup
        pytest.param("list.__class__.__mro__", id="nested-mro"),
        # ❌ __getattribute__
        pytest.param(
            "object.__getattribute__(1, '__class__')",
            id="direct-attribute-method",
        ),
        pytest.param("__builtins__", id="reserved-name"),  # ❌ __builtins__
        # ❌ write __doc__
        pytest.param(
            "class Item: pass\nItem.__doc__ = 'x'", id="dunder-write"
        ),
    ],
)
def test_restricted_attributes(sandbox: SandboxProcess, code: str) -> None:
    # Reject direct access to private runtime state and dunder writes.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


@pytest.mark.parametrize(
    "operation",
    [
        "getattr(item, name)",  # ❌ read __dict__
        "getattr(item, name, None)",  # ❌ read with default __dict__
        "hasattr(item, name)",  # ❌ check __dict__
        "setattr(item, name, {})",  # ❌ write __dict__
        "delattr(item, name)",  # ❌ delete __dict__
    ],
)
def test_runtime_attribute_checks(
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


def test_allowed_runtime_attribute(sandbox: SandboxProcess) -> None:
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


@pytest.mark.parametrize(
    "code",
    [
        # Catch the error, then try to see where it happened.
        # ❌ error.__traceback__
        pytest.param(
            "try:\n    raise ValueError('test')\n"
            "except ValueError as error:\n    error.__traceback__",
            id="exception-traceback",
        ),
        # ❌ Line number from a second, real traceback entry.
        pytest.param(
            """
def fail():
    raise ValueError("test")

def run():
    try:
        fail()
    except ValueError as error:
        print(error.__traceback__.tb_next.tb_lineno)

run()
""",
            id="nested-traceback-line",
        ),
        # Try to see where the generator will run next.
        # ❌ items.gi_frame
        pytest.param(
            "items = (n for n in range(1))\nitems.gi_frame",
            id="generator-frame",
        ),
        # Try to see where the coroutine will run next.
        # ❌ job.cr_frame
        pytest.param(
            "async def task():\n    return 1\n"
            "job = task()\ntry:\n    job.cr_frame\nfinally:\n    job.close()",
            id="coroutine-frame",
        ),
    ],
)
def test_runtime_objects_hide_frames(
    sandbox: SandboxProcess, code: str
) -> None:
    # Pytest runs this test once for each example above.
    # Each example tries to read details Python keeps about running code,
    # like line numbers and local variables.
    # Each test passes only if the sandbox blocks that read.
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.stdout == ""
    _assert_attribute_denied(result)


@pytest.mark.parametrize("prefix", ["f_", "tb_", "gi_", "cr_", "ag_", "co_"])
def test_frame_attribute_prefixes(
    sandbox: SandboxProcess, prefix: str
) -> None:
    # ❌ f_, tb_, gi_, cr_, ag_, co_
    code = f"""
class Item:
    {prefix}sample = 1

Item.{prefix}sample
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


@pytest.mark.parametrize("field", ["f_globals", "f_builtins"])
def test_frame_fields_on_nested_objects(
    sandbox: SandboxProcess, field: str
) -> None:
    # Fake frame, ordinary numbers. Only the final field is restricted.
    # ❌ f_globals, f_builtins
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


# --- Attribute access: module proxies and string formatting -------------


def test_restricted_member_import(sandbox: SandboxProcess) -> None:
    # An allowed package must also check members imported by name.
    # ✅ import json
    # ❌ codecs
    _import_allowed_module(sandbox, "json")
    result = sandbox.execute(
        "from json import codecs", task_deadline=time.monotonic() + 30
    )
    _assert_attribute_denied(result)


# ✅ import  |  ❌ operation
@pytest.mark.parametrize(
    ("module", "operation"),
    [
        ("math", "math._mod"),  # ❌ _mod
        # ❌ _urandom
        ("random", "getattr(random, '_ur' + 'andom')"),
        ("math", "math.pi = 0"),  # ❌ write math.pi
        # ❌ delete math.pi
        ("math", "del math.pi"),
        ("typing", "typing.sys"),  # ❌ sys
        ("json", "json.codecs"),  # ❌ codecs
        ("re", "re.enum.sys"),  # ❌ sys
        # These helpers can read attributes on behalf of the caller.
        # ❌ attrgetter
        ("operator", "operator.attrgetter"),
        # ❌ methodcaller
        ("operator", "operator.methodcaller"),
        # ❌ Formatter
        ("string", "string.Formatter"),
        # Check the entry points without evaluating code or annotations.
        # ❌ ForwardRef
        ("typing", "typing.ForwardRef"),
        # ❌ get_type_hints
        ("typing", "typing.get_type_hints"),
        # ❌ types.CodeType
        ("typing", "typing.types.CodeType"),
        # ❌ types.FunctionType
        ("typing", "typing.types.FunctionType"),
        # ❌ Formatter
        (
            "string",
            """
class Item:
    _count = 3
string.Formatter().format('{0._count}', Item())
""",
        ),
        # ❌ Formatter with a double-underscore field
        ("string", "string.Formatter().format('{0.__name__}', int)"),
        # ❌ get_type_hints
        (
            "typing",
            "def f() -> 'int': return 1\ntyping.get_type_hints(f, {}, {})",
        ),
        # ❌ ForwardRef
        (
            "typing",
            """
def f() -> typing.ForwardRef('int'):
    return 1
typing.get_type_hints(f)
""",
        ),
        # ❌ ForwardRef evaluation
        ("typing", "typing.ForwardRef('int')._evaluate({}, {}, frozenset())"),
        # ❌ Direct calls. A missing-argument TypeError must fail the test.
        ("typing", "typing.types.CodeType()"),
        ("typing", "typing.types.FunctionType()"),
        # Copy a harmless function's code and run the copy.
        # ❌ types.CodeType
        (
            "typing",
            """
def seven():
    return 7

copied = typing.types.CodeType.replace(seven.__code__)
print(typing.types.FunctionType(copied, {})())
""",
        ),
        # Reuse the original code to test function creation on its own.
        # ❌ types.FunctionType
        (
            "typing",
            """
def seven():
    return 7

copy_of_seven = typing.types.FunctionType(seven.__code__, {})
print(copy_of_seven())
""",
        ),
    ],
)
def test_module_proxy_blocks_restricted_reads_and_all_writes_and_deletes(
    sandbox: SandboxProcess, module: str, operation: str
) -> None:
    # You can read math.pi, but you cannot change or delete it.
    # The proxy must hide its original module and restricted helpers.
    # Block restricted modules even through another module, as in re.enum.sys.
    _import_allowed_module(sandbox, module)
    result = sandbox.execute(operation, task_deadline=time.monotonic() + 30)
    _assert_attribute_denied(result)


def test_annotation_evaluation_has_no_side_effects(
    sandbox: SandboxProcess,
) -> None:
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
    # Keep ordinary reads and calls available on protected modules.
    # ✅ math.pi, math.isqrt(16)
    code = "import math\nprint(3 < math.pi < 4, math.isqrt(16))"
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "True 4\n"


def test_allowed_formatting(sandbox: SandboxProcess) -> None:
    # Ordinary formatting and f-strings must still work.
    # ✅ format, format_map, f-strings
    code = """
print("{} {}".format(1, 2))
print("{count}".format_map({"count": 3}))
print(f"{4:02d}")
"""
    result = sandbox.execute(code, task_deadline=time.monotonic() + 30)
    assert result.status == "ok", result.error
    assert result.stdout == "1 2\n3\n04\n"


@pytest.mark.parametrize(
    "operation",
    [
        'render = "{0._count}".format\nrender(item)',  # ❌ _count
        'str.format("{0._count}", item)',  # ❌ _count
        'getattr("{0._count}", "for" + "mat")(item)',  # ❌ _count
        '"{item._count}".format_map({"item": item})',  # ❌ _count
        '"{0:{1._count}}".format(1, item)',  # ❌ _count as width
        # ❌ double-underscore fields, even inside a width specification
        'render = "{0.__name__}".format\nrender(Item)',
        '"{0:{1.__doc__}}".format(1, Width)',
    ],
)
def test_private_format_fields(
    sandbox: SandboxProcess, operation: str
) -> None:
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


# --- Public exports of allowed modules ----------------------------------


@pytest.mark.parametrize("module", (*DEFAULT_ROOTS, "_strptime"))
def test_public_module_exports(sandbox: SandboxProcess, module: str) -> None:
    # Each worker starts with one root. Check nested modules without
    # calling any of the functions they expose.
    # ❌ exposed blocked_modules or blocked_attributes
    code = f"""
import {module} as root

blocked_attributes = {{
    "open", "fdopen", "open_code", "system", "popen", "exec", "eval",
    "CodeType", "FunctionType", "LambdaType", "FrameType", "TracebackType",
    "BuiltinFunctionType", "MethodType", "ModuleType",
    "attrgetter", "methodcaller", "Formatter", "vformat", "get_field",
    "ForwardRef", "get_type_hints",
}}
blocked_modules = {{
    "sys", "os", "subprocess", "socket", "builtins", "importlib", "ctypes",
    "pathlib", "shutil", "codecs", "io", "_io", "tempfile", "pickle",
    "shelve", "marshal", "zipfile", "tarfile", "ssl", "http", "urllib",
    "inspect", "site", "sysconfig", "types", "sre_compile", "stdlib_re",
    "contextlib",
}}
pending = [root]
checked = set()
while pending:
    current = pending.pop()
    if current.__name__ in blocked_modules:
        raise AssertionError("Restricted module exposed")
    if current.__name__ in checked:
        continue
    checked.add(current.__name__)
    public = [name for name in dir(current) if not name.startswith("_")]
    if current is root and not public:
        raise AssertionError("Empty public interface")
    for name in public:
        try:
            value = getattr(current, name)
        except PermissionError:
            continue
        if name in blocked_attributes:
            raise AssertionError("Restricted export on " + current.__name__)
        # Queue module proxies too. We still need to check what the
        # module behind each proxy exposes, such as sys on re.enum.
        if type(value).__name__ == "module" or type(value) is type(root):
            pending.append(value)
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
