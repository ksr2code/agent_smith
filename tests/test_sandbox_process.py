"""Start and stop the worker from the parent process."""

import os
import signal
import subprocess
import sys
import threading
from typing import Any
from unittest.mock import Mock

import pytest

from contracts import ToolInfo
from sandbox import process
from sandbox.config import load_config
from sandbox.process import SandboxError, SandboxProcess


def test_start_and_shutdown() -> None:
    # Verify a real worker starts, is reused, and shuts down cleanly.
    tool = ToolInfo(
        name="read-item",
        python_name="read_item",
        description="Read an item.",
        input_schema={},
        parameter_order=("x",),
    )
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
