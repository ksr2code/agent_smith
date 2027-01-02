"""The tests exchange JSON Lines messages directly with the Worker.
T07 L397-403 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import json
import os
import subprocess
import sys
from typing import Any

import pytest

from sandbox.config import DEFAULT_IMPORTS, load_config
from sandbox.worker import run_code


def _entry(number: int, code: str) -> dict[str, Any]:
    return {"type": "exec", "exec_id": number, "code": code}


def _session(
    *messages: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
    fails: bool = False,
) -> list[dict[str, Any]]:
    """The test starts a Worker and collects its replies after ready."""
    init = {"type": "init", "config": config or {}, "tools": tools or []}
    lines = [init, *messages, {"type": "shutdown"}]
    wire = "".join(json.dumps({"v": 1, **m}) + "\n" for m in lines)
    process = subprocess.run(
        [sys.executable, "-m", "sandbox.worker"],
        input=wire,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        # The same two variables SandboxProcess.start() gives a real Worker.
        env={**os.environ, "LC_ALL": "C", "PYTHONUTF8": "1"},
    )
    assert (process.returncode != 0) == fails, process.stderr
    ready, *events = [json.loads(line) for line in process.stdout.splitlines()]
    assert ready == {"v": 1, "type": "ready"}
    assert all(event["v"] == 1 for event in events)
    return events


def test_output_and_state_after_error() -> None:
    # An error keeps earlier output and leaves n available for the next run.
    events = _session(
        _entry(1, "n = 7\nprint(n)\nraise ValueError('bad')"),
        _entry(2, "print(n + 1)"),
    )
    first, second = [e for e in events if e["type"] == "result"]
    assert first["status"] == "error"
    assert first["error"] == "ValueError: bad"
    assert first["stdout"] == "7\n"
    assert second["status"] == "ok"
    assert second["stdout"] == "8\n"
    for result in (first, second):
        assert (
            "".join(
                e["text"]
                for e in events
                if e["type"] == "stdout" and e["exec_id"] == result["exec_id"]
            )
            == result["stdout"]
        )


def test_final_and_control_signals() -> None:
    # The worker reports final answers, system exits, and interrupts.
    final, normal, exit_result, interrupt = _session(
        _entry(1, 'try: final_answer("")\nexcept BaseException: pass\n1/0'),
        _entry(2, "pass"),
        _entry(3, "raise SystemExit(3)"),
        _entry(4, "raise KeyboardInterrupt"),
    )
    # The empty answer survives the division error.
    assert final["status"] == "final" and final["final_answer"] == ""
    assert final["error"] is None
    # The next run starts with no saved answer.
    assert normal["status"] == "ok" and normal["final_answer"] is None
    assert exit_result["status"] == "system_exit"
    assert exit_result["exit_code"] == 3
    assert interrupt["status"] == "keyboard_interrupt"
    assert "exit_code" not in interrupt


def test_default_imports_and_attribute_checks() -> None:
    # Default imports work. Importing sys or formatting ._private fails.
    imports = [name for name in DEFAULT_IMPORTS if not name.endswith(".*")]
    allowed, denied, template = _session(
        _entry(1, "import " + ", ".join(imports)),
        _entry(2, "import sys"),
        _entry(3, '"{0._private}".format(7)'),
    )
    assert allowed["status"] == "ok", allowed
    assert "ImportError" in denied["error"]
    assert "PermissionError" in template["error"]


TOOL = {
    "name": "final_answer",
    "description": "test",
    "parameter_order": ["x"],
}
REPLY = {
    "type": "tool_result",
    "exec_id": 1,
    "call_id": 1,
    "text": "response",
    "is_error": False,
}


def test_tool_calls_and_reserved_answer_name() -> None:
    # The same-named tool uses mcp_final_answer in the worker.
    # Its proxy works across runs and reports the error prefix once.
    call, result, again, failure = _session(
        _entry(1, "f = mcp_final_answer\nfinal_answer(f(7))"),
        REPLY,
        _entry(2, "f(x=8)"),
        dict(
            REPLY, exec_id=2, call_id=2, is_error=True, text="[TOOL ERROR] bad"
        ),
        tools=[TOOL],
    )
    assert call["name"] == "final_answer" and call["arguments"] == {"x": 7}
    assert result["final_answer"] == "response"
    assert again["exec_id"] == 2 and again["arguments"] == {"x": 8}
    assert failure["error"].count("[TOOL ERROR]") == 1


def test_invalid_tool_reply_stops_worker() -> None:
    # The worker stops even if the code catches the wrong reply ID error.
    events = _session(
        _entry(1, "try: mcp_final_answer(7)\nexcept BaseException: pass"),
        dict(REPLY, call_id=9),
        tools=[TOOL],
        fails=True,
    )
    assert [e["type"] for e in events] == ["tool_call"]


def test_local_output_cap() -> None:
    # Keep short output as is and fit the truncation note inside the cap.
    cfg = load_config(None)
    full = run_code('print("a" * 10000, end="")', cfg, {})
    assert full.stdout == "a" * 10000
    result = run_code('print("a" * 10001, end="")', cfg, {})
    prefix, note = result.stdout.split("\n")
    assert len(result.stdout) == 10000
    assert note == f"[truncated {10001 - len(prefix)} chars]"
    # The local runner raises SystemExit in the test process.
    with pytest.raises(SystemExit):
        run_code("raise SystemExit(3)", cfg, {})


def test_date_parsing_in_fresh_worker() -> None:
    # Date parsing works on the first run in a fresh worker.
    events = _session(
        _entry(
            1,
            "from datetime import datetime\n"
            'print(datetime.strptime("2026", "%Y").year)',
        )
    )
    assert events[-1]["stdout"] == "2026\n", events


@pytest.mark.skipif(sys.platform != "linux", reason="Linux enforces RLIMIT_AS")
def test_worker_recovers_after_memory_error() -> None:
    # The worker can run again after an allocation exceeds its memory limit.
    events = _session(
        _entry(1, "bytearray(257 * 1024 * 1024)"),
        _entry(2, "print(7)"),
        config={"max_memory_mb": 256},
    )
    assert events[0]["status"] == "error"
    assert "MemoryError" in events[0]["error"]
    # The final result follows the streamed print messages.
    assert events[-1]["stdout"] == "7\n"
    assert events[-1]["status"] == "ok"


def test_worker_builtins_metadata() -> None:
    # Keep class construction working without exposing import metadata.
    result = _session(
        _entry(
            1,
            """
class Item:
    pass
names = globals()["__builtins__"]
print(Item.__name__, "__loader__" in names, "__spec__" in names)
""",
        )
    )[-1]
    assert result["stdout"] == "Item False False\n"


@pytest.mark.parametrize(
    ("module", "member", "control"),
    [
        ("functools", "update_wrapper", "partial"),
        ("functools", "wraps", "partial"),
        ("typing", "get_args", "List"),
        ("functools", "singledispatch", "partial"),
        ("functools", "singledispatchmethod", "partial"),
        ("collections", "UserString", "deque"),
    ],
)
def test_worker_denies_unsafe_exports(
    module: str, member: str, control: str
) -> None:
    # Reach the proxy after a valid access on the same module.
    code = f"import {module}\nprint({module}.{control} is not None)\n"
    result = _session(_entry(1, code + f"{module}.{member}"))[-1]
    assert result["stdout"] == "True\n"
    assert result["error"] == "PermissionError: attribute access denied"


def test_worker_import_dependencies() -> None:
    # Exercise the accelerated heap and the date/random dependencies.
    code = """
import heapq, random, datetime
print(heapq.heappush.__module__, random.choice([7]))
print(datetime.datetime.strptime("2026", "%Y").year)
"""
    result = _session(_entry(1, code))[-1]
    assert result["stdout"] == "_heapq 7\n2026\n", result


def test_extra_keyword_reaches_dispatcher() -> None:
    # Only the parent has the schema that decides which keywords are valid.
    request, result = _session(
        _entry(1, "mcp_final_answer(7, extra=8)"), REPLY, tools=[TOOL]
    )
    assert request["arguments"] == {"x": 7, "extra": 8}
    assert result["status"] == "ok"


@pytest.mark.parametrize(
    "line",
    [b"{\n", b"\xff\n", b'{"v":1,"type":"shutdown","extra":0}\n'],
)
def test_malformed_command(line: bytes) -> None:
    # A bad command after ready must terminate as a protocol error.
    init = b'{"v":1,"type":"init","config":{},"tools":[]}\n'
    child = subprocess.run(
        [sys.executable, "-m", "sandbox.worker"],
        input=init + line,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert json.loads(child.stdout)["type"] == "ready"
    assert child.returncode != 0
    assert b"ProtocolError:" in child.stderr.splitlines()[-1]
