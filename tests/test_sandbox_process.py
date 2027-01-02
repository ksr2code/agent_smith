"""The tests exercise how the parent starts, uses and stops a Worker.
T08 L433-459 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import pytest

from contracts import ToolArguments, ToolInfo, ToolReply
from sandbox import process
from sandbox.config import load_config
from sandbox.output import FINAL_ANSWER_CAP, OUTPUT_CAP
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
    """The test gives the parent one tool and a one-second Worker limit."""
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
    """The test Worker sends output to the parent, then simulates failure."""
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
        # The fake Worker closes stdout and sleeps for 20 seconds.
        # The parent detects EOF in execute() and waits up to 0.1 seconds.
        # The Worker is still alive, so the parent reports a pipe failure.
        ("os.close(1)\ntime.sleep(20)", "worker closed before result"),
        # The fake Worker adds "extra" to a valid result. The parent
        # rejects the unknown field in _result().
        (
            """print('{"v":1,"type":"result","exec_id":1,"status":"ok",'
      '"stdout":"","error":null,"final_answer":null,"extra":1}',
      flush=True)""",
            "unexpected result field",
        ),
        # The fake Worker writes "{" without a newline. The parent
        # rejects the unfinished line in _decode_event() before parsing JSON.
        ("os.write(1, b'{')\nos._exit(7)", "incomplete worker message"),
        # The fake Worker prints "{" with a newline. The parent
        # reaches json.loads() in _decode_event(), but "{" is invalid JSON.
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
        result = parent.execute("print(42)", task_deadline=deadline)
        assert parent._proc is not child
        assert result.status == "ok" and result.stdout == "42\n"
    finally:
        parent.shutdown()


def test_task_deadline_stops_python_code_without_tool_calls() -> None:
    # The Worker prints 20,000 characters, then runs `while True: pass`
    # until the parent stops it at the 1-second task deadline.
    # The parent returns the output it received. The output exceeds the
    # 10,000-character limit, so the parent trims it and adds a notice.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        parent.start()
        start = time.monotonic()
        result = parent.execute(
            "print('x' * 20000)\nwhile True: pass", task_deadline=start + 1
        )
        assert 0.9 <= time.monotonic() - start < 5
        assert result.status == "timeout"
        assert result.error and "task deadline expired" in result.error
        prefix, note = result.stdout.split("\n")
        assert len(result.stdout) == 10_000
        assert note == f"[truncated {20001 - len(prefix)} chars]"
    finally:
        parent.shutdown()


@pytest.mark.parametrize("size", [10000, 10001])
def test_output_boundary_on_worker_death(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    # The test Worker sends one output message, then exits without a result.
    # The parent adds a notice only when output exceeds 10,000 characters.
    code = """
import json
import os

input()
print('{"v":1,"type":"ready"}', flush=True)
input()
print(json.dumps(dict(v=1, type="stdout", exec_id=1, text="x" * SIZE)),
      flush=True)
os._exit(7)
""".replace("SIZE", str(size))
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        result = parent.execute("pass", task_deadline=time.monotonic() + 10)
        assert result.status == "killed"
        assert len(result.stdout) == 10000
        full = "x" * size
        if size == 10000:
            assert result.stdout == full
        else:
            prefix, note = result.stdout.split("\n")
            assert prefix == full[: len(prefix)]
            assert note == f"[truncated {size - len(prefix)} chars]"
    finally:
        parent.shutdown()


def test_worker_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # The test sets three environment variables in the parent process.
    # The test Worker checks its own environment at startup. It should
    # inherit PROBE_VISIBLE, while the parent filters out both API key names.
    monkeypatch.setenv("PROBE_API_KEY", "dummy")
    monkeypatch.setenv("PROBE_Api_Key_SUFFIX", "dummy")
    monkeypatch.setenv("PROBE_VISIBLE", "yes")
    code = """
import os
input()
assert os.environ["PROBE_VISIBLE"] == "yes"
assert "PROBE_API_KEY" not in os.environ
assert "PROBE_Api_Key_SUFFIX" not in os.environ
print('{"v":1,"type":"ready"}', flush=True)
input()
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        parent.start()
    finally:
        parent.shutdown()


def test_worker_environment_pins_the_locale_and_utf8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the Worker inheriting the host's locale settings, which
    # map the locale archive into its limited address space, or
    # PYTHONUTF8=0 turning its text encodings to ASCII.
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    monkeypatch.setenv("PYTHONUTF8", "0")
    code = """
import os
import sys
input()
assert os.environ["LC_ALL"] == "C"
assert os.environ["PYTHONUTF8"] == "1"
assert sys.flags.utf8_mode == 1
assert sys.stdout.encoding.lower() == "utf-8"
print('{"v":1,"type":"ready"}', flush=True)
input()
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        parent.start()
    finally:
        parent.shutdown()


@pytest.mark.skipif(
    sys.platform != "linux", reason="Reads /proc; enforces RLIMIT_AS"
)
def test_memory_limit_leaves_room_under_a_utf8_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the host's locale archive counted against max_memory_mb,
    # which left a 256 MB Worker no room for a large allocation.
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    limited = load_config(None).model_copy(update={"max_memory_mb": 256})
    parent = SandboxProcess(limited, [], Mock())
    try:
        parent.start()
        assert parent._proc is not None
        status = Path(f"/proc/{parent._proc.pid}/status").read_text()
        vm_size_kb = next(
            int(line.split()[1])
            for line in status.splitlines()
            if line.startswith("VmSize")
        )
        assert vm_size_kb < 100 * 1024
        result = parent.execute(
            "x = bytearray(180 * 1024 * 1024)\nprint(len(x) // (1024 * 1024))",
            task_deadline=time.monotonic() + 20,
        )
        assert result.status == "ok", result.error
        assert result.stdout == "180\n"
    finally:
        parent.shutdown()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_worker_interrupt_preserves_output(
    interrupt: type[BaseException],
) -> None:
    # The parent must pass the Worker's earlier prints to the CLI or agent.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(interrupt) as caught:
            parent.execute(
                f"print('before')\nraise {interrupt.__name__}(3)",
                task_deadline=time.monotonic() + 10,
            )
        assert caught.value.stdout == "before\n"
        if isinstance(caught.value, SystemExit):
            assert caught.value.code == 3
    finally:
        parent.shutdown()


def test_reader_failure_preserves_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Break the parent's read end after the first print. A timeout would
    # incorrectly blame the Worker for the parent's pipe failure.
    parent = SandboxProcess(load_config(None), [], Mock())
    parent.start()
    try:
        child = parent._proc
        assert child is not None and child.stdout is not None
        pipe = child.stdout
        decode = parent._decode_event

        def break_pipe(line: bytes) -> dict[str, Any]:
            message = decode(line)
            if message["type"] == "stdout":
                pipe.close()
            return message

        with monkeypatch.context() as patch:
            patch.setattr(parent, "_decode_event", break_pipe)
            with pytest.raises(
                SandboxError, match="read worker stdout"
            ) as err:
                parent.execute(
                    "print('before', end='')\nwhile True: pass",
                    task_deadline=time.monotonic() + 3,
                )
            assert err.value.stdout == "before"
        assert child.poll() is not None
        assert parent._reader is None
    finally:
        parent.shutdown()


def test_reader_close_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    # The reader must report a failed close before it queues EOF.
    parent = SandboxProcess(load_config(None), [], Mock())
    parent.start()
    try:
        child = parent._proc
        assert child is not None and child.stdout is not None
        close = child.stdout.close

        def failed_close() -> None:
            close()
            raise OSError("close failed")

        monkeypatch.setattr(child.stdout, "close", failed_close)
        parent._send(time.monotonic() + 5, "shutdown")
        with pytest.raises(SandboxError, match="close worker stdout"):
            parent._receive(time.monotonic() + 5)
        assert parent._receive(time.monotonic() + 5) == b""
    finally:
        parent.shutdown()


@pytest.mark.parametrize("reply", [None, "invalid"])
def test_invalid_dispatch_reply(reply: str | None) -> None:
    # The parent must reject both missing replies and plain strings.
    dispatch = Mock()
    dispatch.call.return_value = reply
    parent = _tool_parent(dispatch)
    try:
        deadline = time.monotonic() + 10
        result = parent.execute("read_item(1)", task_deadline=deadline)
        assert result.error == "RuntimeError: [TOOL ERROR] invalid tool reply"
        assert (
            parent.execute("print(7)", task_deadline=deadline).stdout == "7\n"
        )
    finally:
        parent.shutdown()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)])
def test_dispatch_interrupt(interrupt: BaseException) -> None:
    # The mock dispatcher raises KeyboardInterrupt or SystemExit in the
    # parent process before it can reply to the Worker's tool request.
    # The parent stops the Worker while it waits for that reply.
    dispatch = Mock()
    dispatch.call.side_effect = interrupt
    parent = _tool_parent(dispatch)
    try:
        deadline = time.monotonic() + 10
        with pytest.raises(type(interrupt)) as caught:
            parent.execute("read_item(1)", task_deadline=deadline)
        assert caught.value is interrupt
        assert parent._proc is None
        assert (
            parent.execute("print(7)", task_deadline=deadline).stdout == "7\n"
        )
    finally:
        parent.shutdown()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)])
def test_dispatch_interrupt_survives_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch, interrupt: BaseException
) -> None:
    # When the Worker requests read_item(1), the mock dispatcher raises
    # KeyboardInterrupt in one test run and SystemExit(3) in the other.
    dispatch = Mock()
    dispatch.call.side_effect = interrupt
    parent = _tool_parent(dispatch)
    failure = OSError("stop failed")
    try:
        with monkeypatch.context() as patch:
            # The parent then tries to stop the waiting Worker.
            # This replacement makes _stop() raise a second error, OSError.
            patch.setattr(parent, "_stop", Mock(side_effect=failure))
            with pytest.raises(type(interrupt)) as caught:
                parent.execute(
                    "read_item(1)", task_deadline=time.monotonic() + 10
                )
            # pytest must catch the exact interrupt the dispatcher raised.
            assert caught.value is interrupt
            # The parent attaches the OSError so pytest can inspect it too.
            assert caught.value.__cause__ is failure
    finally:
        # The patch has ended, so shutdown() uses the real _stop().
        parent.shutdown()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupt_during_a_tool_call_keeps_the_streamed_output(
    interrupt: type[BaseException],
) -> None:
    # An interrupt inside a tool call must keep the earlier print output.
    dispatch = Mock()
    dispatch.call.side_effect = interrupt
    parent = _tool_parent(dispatch)
    try:
        with pytest.raises(interrupt) as caught:
            parent.execute(
                "print('before')\nread_item(1)",
                task_deadline=time.monotonic() + 10,
            )
        assert caught.value.stdout == "before\n"
    finally:
        parent.shutdown()


def test_timeout_cleanup_preserves_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A cleanup error must carry the text printed before the timeout.
    parent = SandboxProcess(load_config(None), [], Mock())
    parent.start()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                parent, "_stop", Mock(side_effect=OSError("stop failed"))
            )
            with pytest.raises(SandboxError, match="stop failed") as caught:
                parent.execute(
                    "print('before')\nwhile True: pass",
                    task_deadline=time.monotonic() + 1,
                )
            assert caught.value.stdout == "before\n"
    finally:
        parent.shutdown()


def test_replaces_worker_with_closed_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = """
import os, time
input()
print('{"v":1,"type":"ready"}', flush=True)
# The test Worker closes file descriptor 1 (stdout) and stays alive.
# The parent's reader thread exits after it reads EOF from the pipe.
os.close(1)
time.sleep(20)
"""
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with monkeypatch.context() as patch:
            patch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
            parent.start()
        reader = parent._reader
        assert reader is not None
        reader.join(timeout=2)
        assert not reader.is_alive()
        result = parent.execute("print(7)", task_deadline=time.monotonic() + 3)
        assert result.stdout == "7\n"
    finally:
        parent.shutdown()


def test_oversized_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reject an unterminated line before the writer closes its pipe.
    monkeypatch.setattr(process, "_MAX_LINE_BYTES", 256)
    step = "os.write(1, b'x' * 257)\ntime.sleep(10)"
    monkeypatch.setattr(process, "_COMMAND", _worker_until_result(step))
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SandboxError, match="too large") as caught:
            parent.execute("pass", task_deadline=time.monotonic() + 2)
        assert caught.value.stdout == "before"
    finally:
        parent.shutdown()


def test_full_inbox_does_not_block_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Give the parent's inbox one slot. After the main thread takes "ready",
    # "first" fills the inbox and the reader needs space to queue "second".
    # The parent must still finish shutdown and clean up its reader thread.
    monkeypatch.setattr(process, "INBOX_SIZE", 1)
    code = """
input()
print('{"v":1,"type":"ready"}')
print('first')
print('second', flush=True)
input()
"""
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        parent.start()
        deadline = time.monotonic() + 2
        # The main thread in the parent process sleeps between checks while
        # the reader thread in the parent process reads from the Worker's
        # stdout pipe and fills the inbox.
        while not parent._inbox.full() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert parent._inbox.full()
    finally:
        parent.shutdown()
    assert parent._reader is None


def test_oversized_final_answer_is_rejected_and_the_worker_recovers() -> None:
    # An oversized answer must be rejected whole, not stored or truncated.
    parent = SandboxProcess(load_config(None), [], Mock())
    deadline = time.monotonic() + 30
    try:
        result = parent.execute(
            f'final_answer("A" * {FINAL_ANSWER_CAP + 1})',
            task_deadline=deadline,
        )
        assert result.status == "error", result.error
        assert result.error
        assert result.error.startswith(
            "ValueError: final answer too large: "
            f"{FINAL_ANSWER_CAP + 1} characters"
        )
        assert result.final_answer is None
        recovered = parent.execute("print(7)", task_deadline=deadline)
        assert recovered.status == "ok", recovered.error
        assert recovered.stdout == "7\n"
    finally:
        parent.shutdown()


def test_final_answer_at_the_limit_is_accepted() -> None:
    # An answer of exactly one million characters must arrive unchanged.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        result = parent.execute(
            f'final_answer("A" * {FINAL_ANSWER_CAP})',
            task_deadline=time.monotonic() + 30,
        )
        assert result.status == "final", result.error
        assert result.final_answer is not None
        assert len(result.final_answer) == FINAL_ANSWER_CAP
    finally:
        parent.shutdown()


def test_long_exception_text_is_capped() -> None:
    # A long error keeps its bytes up to the cap, then the truncation note.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        result = parent.execute(
            'raise ValueError("C" * 50_000)',
            task_deadline=time.monotonic() + 30,
        )
        assert result.status == "error", result.error
        assert result.error
        assert len(result.error) == OUTPUT_CAP
        assert result.error.startswith("ValueError: CCCC")
        assert "truncated" in result.error
    finally:
        parent.shutdown()


def test_oversized_result_fields_are_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A result field over its cap must fail validation in the parent.
    template = """
import json
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
result = dict(v=1, type="result", exec_id=1, status="STATUS",
              stdout="", error=ERROR, final_answer=ANSWER)
print(json.dumps(result), flush=True)
"""
    cases = (
        (
            "final",
            "None",
            f'"A" * ({FINAL_ANSWER_CAP} + 1)',
            "invalid final answer",
        ),
        (
            "error",
            f'"C" * ({OUTPUT_CAP} + 1)',
            "None",
            "invalid error description",
        ),
    )
    for status, error, answer, reason in cases:
        code = template.replace("STATUS", status)
        code = code.replace("ERROR", error)
        code = code.replace("ANSWER", answer)
        with monkeypatch.context() as patch:
            patch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
            parent = SandboxProcess(load_config(None), [], Mock())
            try:
                with pytest.raises(SandboxError, match=reason):
                    parent.execute("pass", task_deadline=time.monotonic() + 30)
                assert parent._proc is None
            finally:
                parent.shutdown()


def test_long_exit_code_text_is_capped() -> None:
    # A long exit code keeps its bytes up to the cap, then the note.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SystemExit) as caught:
            parent.execute(
                'raise SystemExit("X" * 50_000)',
                task_deadline=time.monotonic() + 30,
            )
        code = caught.value.code
        assert isinstance(code, str)
        assert len(code) == OUTPUT_CAP
        assert code.startswith("XXXX")
        assert "truncated" in code
    finally:
        parent.shutdown()


def test_huge_exit_code_int_is_bounded() -> None:
    # A huge integer exit code is described, not sent in full.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SystemExit) as caught:
            parent.execute(
                "raise SystemExit(10 ** 5000)",
                task_deadline=time.monotonic() + 30,
            )
        assert caught.value.code == (
            f"<exit code with {(10**5000).bit_length()} bits>"
        )
    finally:
        parent.shutdown()


@pytest.mark.parametrize(
    ("literal", "expected"),
    [("True", 1), ("False", 0), ("0", 0), ("1", 1)],
)
def test_boolean_exit_code_reaches_parent_as_int(
    literal: str, expected: int
) -> None:
    # A boolean exit code arrives as the matching integer.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SystemExit) as caught:
            parent.execute(
                f"raise SystemExit({literal})",
                task_deadline=time.monotonic() + 30,
            )
        assert type(caught.value.code) is int
        assert caught.value.code == expected
    finally:
        parent.shutdown()


def test_oversized_exit_code_in_a_worker_message_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A forged exit code over the cap must fail validation in the parent.
    code = """
import json
input()
print('{"v":1,"type":"ready"}', flush=True)
input()
result = dict(v=1, type="result", exec_id=1, status="system_exit",
              stdout="", error=None, final_answer=None,
              exit_code="E" * (CAP + 1))
print(json.dumps(result), flush=True)
""".replace("CAP", str(OUTPUT_CAP))
    monkeypatch.setattr(process, "_COMMAND", [sys.executable, "-c", code])
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        with pytest.raises(SandboxError, match="invalid exit code"):
            parent.execute("pass", task_deadline=time.monotonic() + 30)
        assert parent._proc is None
    finally:
        parent.shutdown()


def test_first_answer_survives_an_oversized_second_call() -> None:
    # The first answer wins even when a later answer is oversized.
    parent = SandboxProcess(load_config(None), [], Mock())
    try:
        code = f"""
try:
    final_answer("first")
except BaseException:
    pass
final_answer("A" * {FINAL_ANSWER_CAP + 1})
"""
        result = parent.execute(code, task_deadline=time.monotonic() + 30)
        assert result.status == "final", result.error
        assert result.final_answer == "first"
    finally:
        parent.shutdown()
