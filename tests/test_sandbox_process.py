"""Test the worker lifecycle and execution from the parent process."""

import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import Mock, call

import pytest

from contracts import ToolArguments, ToolInfo, ToolReply
from sandbox import process
from sandbox.config import load_config
from sandbox.process import SandboxError, SandboxProcess


def _read_item_tool() -> ToolInfo:
    return ToolInfo(
        name="read-item",
        python_name="read_item",
        description="Read an item.",
        input_schema={},
        parameter_order=("x",),
    )


def test_start_and_shutdown() -> None:
    # Verify a real worker starts, is reused, and shuts down cleanly.
    tool = _read_item_tool()
    # Create the worker manager in the parent, with a mock tool dispatcher.
    parent = SandboxProcess(load_config(None), [tool], Mock())
    try:
        # Start the real worker and wait for it to be ready.
        parent.start()
        # Save the existing subprocess handle for the assertions below.
        child = parent._proc
        assert child is not None and child.poll() is None
        # Check that the worker leads its own process group.
        assert os.getpgid(child.pid) == child.pid
        # Starting again must reuse the live worker.
        parent.start()
        assert parent._proc is child
    finally:
        parent.shutdown()
    # A second shutdown must be safe after the first one closes the pipes.
    parent.shutdown()
    assert child.returncode == 0
    assert child.stdin.closed and child.stdout.closed


@pytest.mark.parametrize(
    "startup_code, expected_error",
    [
        # The reply cannot be parsed as JSON.
        ("print('not JSON', flush=True)", "invalid ready message"),
        # The version must be an integer, not a boolean.
        (
            'print(\'{"v":true,"type":"ready"}\', flush=True)',
            "expected worker ready",
        ),
        # A result message cannot serve as the startup confirmation.
        (
            'print(\'{"v":1,"type":"result"}\', flush=True)',
            "expected worker ready",
        ),
        # The worker exits before sending ready.
        ("raise SystemExit(1)", "closed before ready"),
        # The worker stays alive without sending ready before the deadline.
        ("import time; time.sleep(20)", "startup timed out"),
    ],
)
def test_start_failure_cleans_up_worker(
    monkeypatch: pytest.MonkeyPatch, startup_code: str, expected_error: str
) -> None:
    # A missing or invalid ready message must not leave a child running.
    monkeypatch.setattr(
        process, "_COMMAND", [sys.executable, "-c", "input()\n" + startup_code]
    )
    monkeypatch.setattr(process, "_START_TIMEOUT", 1.0)
    parent = SandboxProcess(load_config(None), [], Mock())
    children = []
    popen = subprocess.Popen

    def record_child(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", record_child)
    with pytest.raises(SandboxError, match=expected_error):
        parent.start()
    assert len(children) == 1 and children[0].returncode is not None
    assert parent._proc is None
    parent.shutdown()


def test_unresponsive_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force cleanup if a worker ignores both shutdown and SIGTERM.
    code = """
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
time.sleep(20)
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    parent.start()
    child = parent._proc
    parent.shutdown()
    assert child is not None and child.returncode == -signal.SIGKILL


def test_cleanup_after_wait_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify a failed shutdown still closes the pipes and stops the reader.
    # Verify the worker handle is kept so shutdown can be tried again.
    code = """
import time
input()
print('{"v":1,"type":"ready"}', flush=True)
time.sleep(20)
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    parent.start()
    child = parent._proc
    reader = parent._reader
    assert child is not None and reader is not None

    def time_out(timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired(child.args, timeout or 0)

    try:
        # Skip real signals and force wait() to time out on the first try.
        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", lambda pid, sig: None)
            patch.setattr(child, "wait", time_out)
            with pytest.raises(SandboxError, match="worker did not exit"):
                parent.shutdown()
        assert child.stdin is not None and child.stdin.closed
        assert child.stdout is not None and child.stdout.closed
        assert not reader.is_alive()
        assert parent._proc is child
    finally:
        # Retry with real signals and wait() after the patches are removed.
        parent.shutdown()
    assert parent._proc is None


def test_slow_reader_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify the reader closes stdout after shutdown times out.
    parent = SandboxProcess(load_config(None), [], Mock())
    parent.start()
    child = parent._proc
    reader = parent._reader
    assert child is not None and child.stdout is not None
    assert reader is not None

    # Both EOF and a stop request lead the reader to close stdout.
    release = threading.Event()
    close_stdout = child.stdout.close

    def delayed_close() -> None:
        if threading.current_thread() is reader:
            # Cap the delay at 8 s, longer than the 1 s shutdown wait.
            release.wait(timeout=8)
        close_stdout()

    monkeypatch.setattr(child.stdout, "close", delayed_close)
    try:
        with pytest.raises(SandboxError, match="reader did not stop"):
            parent.shutdown()
        assert reader.is_alive()
        assert not child.stdout.closed
    finally:
        # Release the reader even if an assertion fails.
        release.set()
        reader.join(timeout=2)
    assert not reader.is_alive()
    assert child.stdout.closed
    # Retry shutdown to clear the process and reader references.
    parent.shutdown()
    assert parent._proc is None and parent._reader is None


def test_start_error_survives_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify the startup error remains visible alongside the cleanup error.
    # The empty JSON object lacks the version and ready message type.
    code = "input(); print('{}', flush=True)"
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    stop = parent._stop

    def fail_after_cleanup() -> None:
        stop()
        # Simulate a cleanup error after the real cleanup succeeds.
        raise SandboxError("cleanup failed")

    monkeypatch.setattr(parent, "_stop", fail_after_cleanup)
    with pytest.raises(SandboxError, match="expected worker ready") as exc:
        parent.start()
    assert "cleanup failed" in str(exc.value)


def test_sequential_entries() -> None:
    # Keep variables across three entries, but return only the current output.
    parent = SandboxProcess(load_config(None), [], Mock())
    deadline = time.monotonic() + 30
    try:
        parent.start()
        first = parent.execute("n = 6", task_deadline=deadline)
        second = parent.execute("n *= 7; print(n)", task_deadline=deadline)
        last = parent.execute("final_answer(str(n))", task_deadline=deadline)
        assert first.status == "ok" and first.stdout == ""
        assert second.status == "ok" and second.stdout == "42\n"
        assert last.status == "final" and last.final_answer == "42"
        assert last.stdout == ""
    finally:
        parent.shutdown()


def test_output_limit() -> None:
    # The truncation notice must fit inside the 10,000-character limit.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        parent.start()
        result = parent.execute(
            "print('x' * 11000)", task_deadline=time.monotonic() + 30
        )
        assert result.status == "ok"
        assert len(result.stdout) == 10_000
        assert "[truncated " in result.stdout
    finally:
        parent.shutdown()


def test_stale_result() -> None:
    # A late result from entry 1 must not finish entry 2.
    parent = SandboxProcess(load_config(None), [], Mock())
    deadline = time.monotonic() + 30
    try:
        parent.execute("n = 42", task_deadline=deadline)
        parent._inbox.put(
            b'{"v":1,"type":"result","exec_id":1,"status":"ok",'
            b'"stdout":"old","error":null,"final_answer":null}\n'
        )
        result = parent.execute("print(n)", task_deadline=deadline)
        assert result.stdout == "42\n"
    finally:
        parent.shutdown()


def test_invalid_result_keeps_output(monkeypatch: pytest.MonkeyPatch) -> None:
    # A missing answer must raise a protocol error with the output so far.
    code = """
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
print('{"v":1,"type":"stdout","exec_id":1,"text":"before"}')
# A final result requires a string answer. Send null to test rejection.
print('{"v":1,"type":"result","exec_id":1,"status":"final",'
      '"stdout":"","error":null,"final_answer":null}', flush=True)
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SandboxError, match="missing final answer") as exc:
            parent.execute("pass", task_deadline=time.monotonic() + 30)
        # The error preserves "before" from the first reply.
        assert exc.value.stdout == "before"
        assert parent._proc is None
    finally:
        parent.shutdown()


def test_expired_deadline() -> None:
    # Reject an expired task before starting a worker or sending code.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SandboxError, match="task deadline expired"):
            parent.execute("pass", task_deadline=time.monotonic() - 1)
        assert parent._proc is None
    finally:
        parent.shutdown()


def _tool_parent(dispatch: Mock) -> SandboxProcess:
    """Give a real worker one tool with a one-second execution limit."""
    # Copy the default config and override only the execution time.
    # The parent adds five seconds of grace, for six seconds in total.
    cfg = load_config(None).model_copy(
        update={"max_execution_time_seconds": 1}
    )
    tool = _read_item_tool()
    return SandboxProcess(cfg, [tool], dispatch)


def test_tool_calls() -> None:
    # Each call must use the original name and receive its own reply.
    dispatch = Mock()
    dispatch.call.side_effect = [
        ToolReply(is_error=False, text="first"),
        ToolReply(is_error=False, text="second"),
    ]
    parent = _tool_parent(dispatch)
    deadline = time.monotonic() + 30
    try:
        result = parent.execute(
            "print(read_item(1), read_item(x=2))", task_deadline=deadline
        )
        assert result.status == "ok" and result.stdout == "first second\n"
        assert dispatch.call.call_args_list == [
            call(
                "read-item", ToolArguments(values={"x": 1}), deadline=deadline
            ),
            call(
                "read-item", ToolArguments(values={"x": 2}), deadline=deadline
            ),
        ]
    finally:
        parent.shutdown()


@pytest.mark.parametrize(
    "failure",
    [
        ToolReply(is_error=True, text="missing"),
        ToolReply(is_error=True, text="[TOOL ERROR] missing"),
        ValueError("missing"),
    ],
)
def test_tool_failure(failure: ToolReply | Exception) -> None:
    # A failed tool reports one prefix and leaves the worker usable.
    dispatch = Mock()
    dispatch.call.side_effect = [failure]
    parent = _tool_parent(dispatch)
    deadline = time.monotonic() + 30
    try:
        result = parent.execute("n = 7; read_item(n)", task_deadline=deadline)
        assert result.status == "error"
        assert result.error == "RuntimeError: [TOOL ERROR] missing"
        assert (
            parent.execute("print(n)", task_deadline=deadline).stdout == "7\n"
        )
    finally:
        parent.shutdown()


def test_slow_tool() -> None:
    # The 8-second tool wait is excluded from the execution budget.
    # It counts toward the 30-second task budget and finishes in time.
    # The worker should receive the tool reply and finish successfully.
    def slow_call(*args: Any, **kwargs: Any) -> ToolReply:
        time.sleep(8)
        return ToolReply(is_error=False, text="done")

    dispatch = Mock()
    dispatch.call.side_effect = slow_call
    parent = _tool_parent(dispatch)
    try:
        result = parent.execute(
            "print(read_item(1))", task_deadline=time.monotonic() + 30
        )
        assert result.status == "ok" and result.stdout == "done\n"
    finally:
        parent.shutdown()


def test_tool_time_counts_toward_task_deadline() -> None:
    # The 1.1-second tool wait is also excluded from the execution budget.
    # It exceeds the 1-second task budget, so execution should time out.
    # The worker should not receive the late reply or print its text.
    def late_call(*args: Any, **kwargs: Any) -> ToolReply:
        time.sleep(1.1)
        return ToolReply(is_error=False, text="late")

    dispatch = Mock()
    dispatch.call.side_effect = late_call
    parent = _tool_parent(dispatch)
    try:
        parent.start()
        result = parent.execute(
            "print(1); print(read_item(2))", task_deadline=time.monotonic() + 1
        )
        dispatch.call.assert_called_once()
        assert result.status == "timeout" and result.stdout == "1\n"
        assert result.error and "task deadline" in result.error
        assert "output the parent received before the timeout" in result.error
        assert parent._proc is None
    finally:
        parent.shutdown()


def test_duplicate_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # Repeating a call ID must never run the same tool twice.
    code = """
# Parent -> worker: receive init.
input()
# Worker -> parent: report ready.
print('{"v":1,"type":"ready"}', flush=True)
# Parent -> worker: receive exec with code="pass".
input()
request = '{"v":1,"type":"tool_call","exec_id":1,"call_id":1,' \\
          '"name":"read-item","arguments":{"x":1}}'
# Worker -> parent: send tool_call with call_id=1.
print(request, flush=True)
# Parent -> worker: receive tool_result with text="done".
input()
# Worker -> parent: resend call_id=1 for the same exec. Expect rejection.
print(request, flush=True)
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    dispatch = Mock()
    dispatch.call.return_value = ToolReply(is_error=False, text="done")
    parent = _tool_parent(dispatch)
    try:
        with pytest.raises(SandboxError, match="duplicate tool call ID"):
            parent.execute("pass", task_deadline=time.monotonic() + 30)
        dispatch.call.assert_called_once()
    finally:
        parent.shutdown()


def _worker_until_result(last_step: str) -> list[str]:
    """Stream one output message, then simulate a failure before result."""
    code = """
import os
import time
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
print('{"v":1,"type":"stdout","exec_id":1,"text":"before"}', flush=True)
"""
    return [sys.executable, "-c", code + last_step]


def test_worker_death(monkeypatch: pytest.MonkeyPatch) -> None:
    # Preserve streamed output and run only the next entry on a fresh worker.
    parent = SandboxProcess(load_config(None), [], Mock())
    deadline = time.monotonic() + 30
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                process, "_COMMAND", _worker_until_result("os._exit(7)")
            )
            result = parent.execute("pass", task_deadline=deadline)
        # os._exit(7) ends the worker with exit code 7 before any result.
        # The parent reports "killed" and keeps the streamed "before" output.
        assert result.status == "killed" and result.stdout == "before"
        # Exiting the worker discards the variables in its memory.
        assert result.error and "variables were reset" in result.error
        # The parent's reader thread is cleaned up separately.
        assert parent._proc is None and parent._reader is None
        recovered = parent.execute("print(42)", task_deadline=deadline)
        assert recovered.status == "ok" and recovered.stdout == "42\n"
    finally:
        parent.shutdown()


@pytest.mark.parametrize(
    ("last_step", "reason"),
    [
        ("os.close(1)\ntime.sleep(20)", "worker closed before result"),
        ("os.write(1, b'{')\nos._exit(7)", "incomplete worker message"),
        ("print('{', flush=True)\nos._exit(7)", "invalid worker message"),
    ],
)
def test_invalid_worker_stream(
    monkeypatch: pytest.MonkeyPatch, last_step: str, reason: str
) -> None:
    # A live worker closing stdout or a corrupt reply is a protocol failure.
    monkeypatch.setattr(process, "_COMMAND", _worker_until_result(last_step))
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SandboxError, match=reason) as exc:
            parent.execute("pass", task_deadline=time.monotonic() + 30)
        assert exc.value.stdout == "before"
        assert parent._proc is None
    finally:
        parent.shutdown()


def test_worker_dies_between_entries() -> None:
    # A worker lost while idle must be replaced before sending the next entry.
    parent = SandboxProcess(load_config(None), [], Mock())
    deadline = time.monotonic() + 30
    try:
        parent.execute("n = 7", task_deadline=deadline)
        child = parent._proc
        assert child is not None
        child.kill()
        child.wait(timeout=2)
        result = parent.execute("print(42)", task_deadline=deadline)
        assert parent._proc is not child
        assert result.status == "ok" and result.stdout == "42\n"
    finally:
        parent.shutdown()
