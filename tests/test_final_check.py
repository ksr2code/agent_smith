"""Tests for the final validator (T19): grader-exact assembly, a
fresh sandbox per check, and the verdict rule (accept only on status
"ok"; an expired deadline or a plumbing failure is not a verdict —
the validator raises FinalCheckUnavailable instead). The T20 tests
add the MCP arm (the run_tests tool as the checker, the same rule)
and the optional final-check log.
"""

import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest

import agent.final_check
from agent.final_check import (
    FinalCheckDeadlineExceeded,
    FinalCheckLog,
    FinalCheckUnavailable,
    build_final_validator,
    build_mcp_final_validator,
)
from contracts import ToolArguments, ToolDispatcher, ToolInfo, ToolReply
from mcp_client.dispatcher import ToolDispatcher as MCPToolDispatcher
from mcp_client.manager import MCPClientManager
from mcp_tools_mbpp import _assemble
from models import SandboxConfig
from sandbox.config import load_config
from sandbox.process import ExecutionResult, SandboxError, SandboxProcess


def _validator(
    test_imports: list[str], test_list: list[str]
) -> Callable[[str], bool]:
    """A validator with the default config and a 60 s deadline."""
    return build_final_validator(
        load_config(None), test_imports, test_list, time.monotonic() + 60
    )


def _recording() -> tuple[
    type[SandboxProcess], list[SandboxProcess], list[str]
]:
    """A SandboxProcess subclass recording its instances and the code
    of every execute() call."""
    built: list[SandboxProcess] = []
    seen: list[str] = []

    class Recording(SandboxProcess):
        def __init__(
            self,
            cfg: SandboxConfig,
            tools: list[ToolInfo],
            tool_dispatch: ToolDispatcher,
        ) -> None:
            built.append(self)
            super().__init__(cfg, tools, tool_dispatch)

        def execute(
            self, code: str, *, task_deadline: float
        ) -> ExecutionResult:
            seen.append(code)
            return super().execute(code, task_deadline=task_deadline)

    return Recording, built, seen


def test_correct_answer_is_accepted() -> None:
    # Catches: a validator that vetoes a passing fresh run.
    validator = _validator([], ["assert add(1, 2) == 3"])
    assert validator("def add(a, b): return a + b") is True


def test_wrong_answer_is_vetoed() -> None:
    # Catches: a validator that accepts a failing fresh run.
    validator = _validator([], ["assert add(1, 2) == 3"])
    assert validator("def add(a, b): return a - b") is False


def test_masked_import_is_caught() -> None:
    # Catches: a masked import — an answer that never made the import
    # it needs — slipping through: both validator calls are vetoed and
    # the model's own namespace is never involved. The persistent-
    # sandbox case (each check in a fresh namespace) is pinned by
    # test_fresh_namespace_cannot_mask_a_missing_import.
    validator = _validator([], ["assert f() == 2"])
    answer = "def f(): return math.sqrt(4)"
    assert validator(answer) is False
    assert validator(answer) is False


def test_fresh_namespace_cannot_mask_a_missing_import() -> None:
    # Catches: a reused validation sandbox letting a later answer
    # pass on an earlier answer's leftover import.
    passing = "import math\n\n\ndef f():\n    return math.sqrt(4)\n"
    masked = "def f():\n    return math.sqrt(4)\n"
    validator = _validator([], ["assert f() == 2"])
    assert validator(passing) is True
    # With a reused sandbox, the math bound by the first call would
    # let the second call pass too; a fresh namespace vetoes it.
    assert validator(masked) is False


def test_answer_is_validated_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: trimming surrounding blank lines or stripping a leaked
    # fence before the grader-order run.
    answer = "\n\ndef f(): return 1\n"
    tests = ["assert f() == 1"]
    cls, _built, seen = _recording()
    monkeypatch.setattr(agent.final_check, "SandboxProcess", cls)
    validator = _validator([], tests)
    assert validator(answer) is True
    assert seen == [_assemble(answer, [], tests)]


def test_empty_test_imports_assemble_no_imports_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: an imports block injected between code and tests when
    # the task carries no test_imports (e.g. cache/mbpp_11.json).
    code = "def add(a, b): return a + b"
    tests = ["assert add(1, 2) == 3"]
    cls, _built, seen = _recording()
    monkeypatch.setattr(agent.final_check, "SandboxProcess", cls)
    validator = _validator([], tests)
    assert validator(code) is True
    assert seen == [code + "\n" + tests[0] + "\n"]


def test_timeout_is_vetoed() -> None:
    # Catches: a hanging answer accepted instead of vetoed.
    validator = build_final_validator(
        load_config(None), [], [], time.monotonic() + 1
    )
    started = time.monotonic()
    accepted = validator("while True: pass\n")
    elapsed = time.monotonic() - started
    assert accepted is False
    assert elapsed < 3.0


def test_expired_deadline_never_executes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: sandbox work started after the budget's deadline — or
    # expiry answered with an acceptance instead of a raise.
    cls, built, seen = _recording()
    monkeypatch.setattr(agent.final_check, "SandboxProcess", cls)
    validator = build_final_validator(
        load_config(None), [], ["assert f() == 1"], time.monotonic() - 1
    )
    with pytest.raises(FinalCheckDeadlineExceeded):
        validator("def f(): return 1")
    assert built == []
    assert seen == []


def test_sandbox_start_failure_raises_and_still_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: an infrastructure failure misread as a verdict, or a
    # skipped teardown after it.
    shutdowns: list[SandboxProcess] = []

    def broken_start(self: SandboxProcess) -> None:
        raise SandboxError("worker did not start")

    def recording_shutdown(self: SandboxProcess) -> None:
        shutdowns.append(self)

    monkeypatch.setattr(SandboxProcess, "start", broken_start)
    monkeypatch.setattr(SandboxProcess, "shutdown", recording_shutdown)
    validator = _validator([], ["assert f() == 1"])
    with pytest.raises(FinalCheckUnavailable):
        validator("def f(): return 1")
    assert len(shutdowns) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="ps sweep")
def test_no_worker_left_after_each_check() -> None:
    # Catches: a validation sandbox surviving its shutdown.
    validator = _validator([], ["assert add(1, 2) == 3"])
    for _ in range(2):
        assert validator("def add(a, b): return a + b") is True
        listing = subprocess.run(
            ["ps", "-eo", "args"],
            capture_output=True,
            text=True,
            check=False,
        )
        # A failed ps must fail the test, not read as "no worker".
        assert listing.returncode == 0
        assert "sandbox.worker" not in listing.stdout, (
            "a validation worker survived its shutdown"
        )


MCP_TOOLS = Path(__file__).resolve().parent.parent / "mcp_tools_mbpp.py"


class FakeDispatcher:
    """ToolDispatcher double: canned replies, recorded calls."""

    def __init__(self, replies: list[ToolReply]) -> None:
        self._replies = iter(replies)
        self.calls: list[tuple[str, dict[str, object], float]] = []

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        self.calls.append((name, dict(arguments.values), deadline))
        return next(self._replies)


@pytest.mark.parametrize(
    "scenario",
    ["accept", "reject", "infra", "expired"],
    ids=["accepted", "vetoed", "start-failure", "expired-deadline"],
)
def test_sandbox_log_counts_accept_reject_and_infra(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    # Catches: a counter that misses a path, a rejection entry that is
    # not the verbatim answer with its check number, or a check
    # counted after the budget expired (the expired path must touch
    # nothing at all). An unrun check is not a verdict: the infra
    # path raises and counts one infrastructure failure, the expired
    # path raises without touching the log.
    log = FinalCheckLog()
    tests = ["assert f() == 1"]
    answer = "\n\ndef f(): return 1\n"
    deadline = time.monotonic() + 60
    if scenario == "reject":
        answer = "\n\ndef f(): return 2\n"
    if scenario == "infra":

        def broken_start(self: SandboxProcess) -> None:
            raise SandboxError("worker did not start")

        monkeypatch.setattr(SandboxProcess, "start", broken_start)
    if scenario == "expired":
        deadline = time.monotonic() - 1
    validator = build_final_validator(
        load_config(None), [], tests, deadline, log=log
    )
    if scenario == "infra":
        with pytest.raises(FinalCheckUnavailable):
            validator(answer)
        assert (log.checks, log.rejections, log.infra_failures) == (
            1,
            0,
            1,
        )
        assert log.rejected == []
        assert len(log.durations_ms) == 1
    elif scenario == "expired":
        with pytest.raises(FinalCheckDeadlineExceeded):
            validator(answer)
        assert log.to_dict() == {
            "checks": 0,
            "rejections": 0,
            "infra_failures": 0,
            "durations_ms": [],
            "rejected": [],
        }
    else:
        accepted = validator(answer)
        if scenario == "reject":
            assert accepted is False
            assert (log.checks, log.rejections, log.infra_failures) == (
                1,
                1,
                0,
            )
            assert log.rejected == [{"check": 1, "answer": answer}]
        else:
            assert accepted is True
            assert (log.checks, log.rejections, log.infra_failures) == (
                1,
                0,
                0,
            )
            assert log.rejected == []
        assert len(log.durations_ms) == 1


@pytest.mark.parametrize(
    ("reply", "expected", "counts"),
    [
        (
            ToolReply(is_error=False, text='{"success": true}'),
            True,
            (1, 0, 0),
        ),
        (
            ToolReply(
                is_error=False,
                text='{"success": false, "output": "AssertionError"}',
            ),
            False,
            (1, 1, 0),
        ),
        (
            ToolReply(is_error=True, text="worker died"),
            "worker died",
            (1, 0, 1),
        ),
        (
            ToolReply(is_error=False, text="not json"),
            "run_tests returned an unparsable reply",
            (1, 0, 1),
        ),
        (
            ToolReply(is_error=False, text='{"output": "traceback"}'),
            "run_tests returned an unparsable reply",
            (1, 0, 1),
        ),
    ],
    ids=[
        "success",
        "failed-run",
        "error-reply",
        "unparsable",
        "no-success-key",
    ],
)
def test_mcp_validator_vetoes_only_on_a_failed_run(
    reply: ToolReply,
    expected: bool | str,
    counts: tuple[int, int, int],
) -> None:
    # Catches: the MCP arm reading its own plumbing failure (an error
    # reply or an unparsable/non-conforming one) as an acceptance, or
    # a definitive failed run slipping through. An unrun check is not
    # a verdict: the validator raises FinalCheckUnavailable with the
    # reply's error text (or the fixed unparsable note) and counts
    # one infrastructure failure, never a rejection.
    dispatcher = FakeDispatcher([reply])
    log = FinalCheckLog()
    validator = build_mcp_final_validator(
        dispatcher, [], ["assert f() == 1"], time.monotonic() + 60, log=log
    )
    if isinstance(expected, str):
        with pytest.raises(FinalCheckUnavailable) as raised:
            validator("def f(): return 1")
        assert str(raised.value) == expected
    else:
        assert validator("def f(): return 1") is expected
    assert (log.checks, log.rejections, log.infra_failures) == counts
    assert len(log.durations_ms) == 1
    if counts[1] == 0:
        assert log.rejected == []
    else:
        assert log.rejected == [{"check": 1, "answer": "def f(): return 1"}]


def test_mcp_validator_calls_run_tests_with_the_public_tests() -> None:
    # Catches: a renamed tool, a dropped deadline object, copied lists
    # turned into something else, or a None test_imports instead of [].
    deadline = time.monotonic() + 60
    answer = "\n\ndef f(): return 1\n"
    success = ToolReply(is_error=False, text='{"success": true}')
    dispatcher = FakeDispatcher([success])
    validator = build_mcp_final_validator(
        dispatcher, ["import math"], ["assert f() == 1"], deadline
    )
    assert validator(answer) is True
    name, values, sent_deadline = dispatcher.calls[0]
    assert name == "run_tests"
    assert values == {
        "code": answer,
        "test_list": ["assert f() == 1"],
        "test_imports": ["import math"],
    }
    assert sent_deadline is deadline
    empty = FakeDispatcher([success])
    validator = build_mcp_final_validator(
        empty, [], ["assert f() == 1"], deadline
    )
    assert validator(answer) is True
    assert empty.calls[0][1]["test_imports"] == []


def test_mcp_validator_skips_the_call_after_the_deadline() -> None:
    # Catches: tool calls spent after the budget is gone — expiry is
    # not a verdict, so the validator raises without calling the tool
    # and without touching the log.
    dispatcher = FakeDispatcher([])
    log = FinalCheckLog()
    validator = build_mcp_final_validator(
        dispatcher, [], ["assert f() == 1"], time.monotonic() - 1, log=log
    )
    with pytest.raises(FinalCheckDeadlineExceeded):
        validator("def f(): return 1")
    assert dispatcher.calls == []
    assert log.to_dict() == {
        "checks": 0,
        "rejections": 0,
        "infra_failures": 0,
        "durations_ms": [],
        "rejected": [],
    }


def test_mcp_validator_round_trip_with_the_real_tool_server() -> None:
    # Catches: a validator that cannot parse the real mbpp-tools
    # reply, or a server process left behind after the checks. The
    # unique argv marker scopes the sweep to THIS test's server; the
    # server's main() ignores any argument other than "http".
    marker = f"t20-{uuid4().hex}"
    manager = MCPClientManager()
    try:
        manager.connect_stdio(f"{sys.executable} {MCP_TOOLS} {marker}")
        dispatcher = MCPToolDispatcher(manager, manager.list_tools())
        validator = build_mcp_final_validator(
            dispatcher,
            [],
            ["assert add(1, 2) == 3"],
            time.monotonic() + 30.0,
        )
        assert validator("def add(a, b): return a + b") is True
        assert validator("def add(a, b): return a - b") is False
    finally:
        manager.close()
    if sys.platform != "linux":
        return
    deadline = time.monotonic() + 5.0
    while True:
        listing = subprocess.run(
            ["ps", "-eo", "args"],
            capture_output=True,
            text=True,
            check=False,
        )
        # A failed ps must fail the test, not read as "no server".
        assert listing.returncode == 0
        if marker not in listing.stdout:
            break
        assert time.monotonic() < deadline, (
            "the mbpp tools server survived the manager close"
        )
        time.sleep(0.05)
