"""Start and stop the sandbox worker from the parent process."""

import json
import os
import queue
import selectors
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from contracts import ToolDispatcher, ToolInfo
from models import SandboxConfig

_COMMAND = [sys.executable, "-m", "sandbox.worker"]
_START_TIMEOUT = 10.0


class SandboxError(Exception):
    """Report a worker or protocol failure and any output received so far."""

    def __init__(self, message: str, stdout: str = "") -> None:
        """Store the error message and any worker output already received."""
        # Initialize Exception so str(error) shows the error message.
        super().__init__(message)
        # Keep only the output the parent received this time ("" if none).
        self.stdout = stdout


def _read_lines(
    proc: subprocess.Popen[bytes],
    inbox: queue.Queue[bytes],
    stop: threading.Event,
) -> None:
    """Read the worker's stdout in the parent and queue each line.

    Put an empty byte string in the inbox when reading ends.
    """
    # Get the output pipe and save any unfinished line here.
    stdout = proc.stdout
    assert stdout is not None
    partial_line = bytearray()

    try:
        # Make pipe reads return immediately when no data is ready.
        fd = stdout.fileno()
        os.set_blocking(fd, False)

        # Read another batch unless the parent has asked the reader to stop.
        while not stop.is_set():
            try:
                data = os.read(fd, 8 * 1024)
            # If no data is ready, wait briefly or wake on a stop request.
            except BlockingIOError:
                stop.wait(0.01)
                continue

            # At the end of the pipe, queue any final line without a newline.
            if not data:
                if partial_line:
                    inbox.put(bytes(partial_line))
                break

            # Join the new bytes to the previous batch and split at newlines.
            partial_line.extend(data)
            # Save the segment after the last newline for the next read.
            *complete_lines, partial_line = partial_line.split(b"\n")
            # Restore each newline and queue the complete line.
            for line in complete_lines:
                inbox.put(bytes(line) + b"\n")
    finally:
        # Close the pipe and tell the parent that reading has ended.
        stdout.close()
        inbox.put(b"")


class SandboxProcess:
    """Manage a worker in its own process group."""

    def __init__(
        self,
        cfg: SandboxConfig,
        tools: list[ToolInfo],
        tool_dispatch: ToolDispatcher,
    ) -> None:
        """Store the worker settings and tools, and initialize launch state."""
        self._cfg = cfg
        self._tools = tools
        self._dispatch = tool_dispatch
        # Use this Popen object to access the pipes and wait for the worker.
        self._proc: subprocess.Popen[bytes] | None = None
        self._inbox: queue.Queue[bytes] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._reader_stop = threading.Event()

    def start(self) -> None:
        """Send the worker its settings and tools, then wait for ready."""
        if self._proc is not None:
            # poll() returns None while the worker is running.
            if self._proc.poll() is None:
                if self._reader_stop.is_set():
                    raise SandboxError(
                        "worker still needs to exit and be cleaned up"
                    )
                return
            self._stop()

        deadline = time.monotonic() + _START_TIMEOUT
        env = {
            k: v for k, v in os.environ.items() if "API_KEY" not in k.upper()
        }
        try:
            self._proc = subprocess.Popen(
                _COMMAND,
                stdin=subprocess.PIPE,  # Parent to worker
                stdout=subprocess.PIPE,  # Worker to parent
                stderr=subprocess.DEVNULL,  # Discard worker diagnostics
                start_new_session=True,
                env=env,
            )
            assert self._proc.stdin is not None
            os.set_blocking(self._proc.stdin.fileno(), False)
            self._inbox = queue.Queue()
            self._reader_stop = threading.Event()
            # Create the reader thread with a stop signal for cleanup.
            self._reader = threading.Thread(
                target=_read_lines,
                args=(self._proc, self._inbox, self._reader_stop),
                daemon=True,  # Let the parent exit without waiting.
            )
            # Start running _read_lines on that thread.
            self._reader.start()

            # Build a list of tool dictionaries for the init message.
            tools = [
                tool.model_dump(
                    include={"name", "description", "parameter_order"}
                )
                for tool in self._tools
            ]
            self._send(
                deadline, "init", config=self._cfg.model_dump(), tools=tools
            )
            line = self._inbox.get(timeout=max(0, deadline - time.monotonic()))
            if not line.endswith(b"\n"):
                raise SandboxError("worker closed before ready")
            message = json.loads(line.decode("utf-8"))
            if (
                message != {"v": 1, "type": "ready"}
                or type(message["v"]) is not int
            ):
                raise SandboxError("expected worker ready message")
        except BaseException as exc:
            detail = ""
            try:
                # Stop the worker group, reap the worker, and close its pipes.
                # This also waits for the reader thread to finish.
                self._stop()
            except (SandboxError, OSError) as cleanup:
                detail = f" (cleanup failed: {cleanup})"
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, SandboxError):
                if not detail:
                    raise
                reason = str(exc)
            elif isinstance(exc, (queue.Empty, TimeoutError)):
                reason = "worker startup timed out"
            elif isinstance(exc, (UnicodeDecodeError, json.JSONDecodeError)):
                reason = "invalid ready message"
            else:
                reason = "worker failed to start"
            raise SandboxError(reason + detail) from exc

    def _send(self, deadline: float, kind: str, **fields: Any) -> None:
        """Send a protocol message to the worker before the deadline."""
        assert self._proc is not None and self._proc.stdin is not None
        fd = self._proc.stdin.fileno()
        line = json.dumps({"v": 1, "type": kind, **fields}, allow_nan=False)
        # Track the unwritten bytes by slicing without copying them.
        # A newline marks the end of each message.
        data = memoryview((line + "\n").encode())
        with selectors.DefaultSelector() as selector:
            # Watch the worker input pipe for space to write.
            selector.register(fd, selectors.EVENT_WRITE)
            # Keep sending while there are bytes left to write.
            while data:
                # Use the same deadline on every attempt.
                remaining = deadline - time.monotonic()
                # Give up if time ran out or the pipe stays full.
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError
                try:
                    # Write what fits, then keep only the unwritten bytes.
                    data = data[os.write(fd, data) :]
                except BlockingIOError:
                    # Keep the same bytes and wait for space again.
                    continue

    def shutdown(self) -> None:
        """Ask the worker to exit. Calling shutdown again is safe."""
        proc = self._proc
        if proc is None:
            return
        try:
            # Send shutdown only if the worker is running and stdin is open.
            if proc.poll() is None and proc.stdin and not proc.stdin.closed:
                # Ask the worker to exit through its input pipe.
                self._send(time.monotonic() + 1, "shutdown")
                # In worker.py, receive() reads the shutdown message.
                # Wait for the worker to return from main() and exit.
                proc.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            self._stop()

    def _stop(self) -> None:
        """Stop the worker group, reap the worker, and clean up its pipes."""
        proc = self._proc
        if proc is None:  # No worker to clean up.
            return
        if self._reader_stop.is_set() and proc.poll() is not None:
            # The reader was asked to stop, and the worker has exited.
            # Finish reader and pipe cleanup.
            self._close_worker_pipes(proc)
            self._proc = None
            return
        try:
            # 1. Send SIGTERM to the group, then SIGKILL to any survivors.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    # The process group is gone.
                    break
                except PermissionError:
                    # If the group signal fails, try the worker alone.
                    if proc.poll() is None:
                        proc.send_signal(sig)
                if sig == signal.SIGTERM:
                    # Give the worker up to two seconds to exit before SIGKILL.
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        continue
            # 2. Wait for the worker itself to exit. Report a timeout.
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise SandboxError("worker did not exit") from exc
        finally:
            # 3. Clean up the reader and pipes even on failure.
            self._close_worker_pipes(proc)
            # Keep the process handle until the worker and reader exit.
            if proc.poll() is not None and self._reader is None:
                self._proc = None

    def _close_worker_pipes(self, proc: subprocess.Popen[bytes]) -> None:
        """Ask the reader to stop and close the worker pipes."""
        # Ask the reader thread running _read_lines() to stop.
        self._reader_stop.set()
        if proc.stdin is not None:
            proc.stdin.close()
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=1)
            if self._reader.is_alive():
                # The reader closes stdout when it exits.
                raise SandboxError("worker reader did not stop")
        # If the thread never started, the parent still owns stdout.
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        self._reader = None


# T08 step 1: worker startup and shutdown
#
# Parent process (SandboxProcess)                  Worker subprocess
# _proc holds the Popen handle                     sandbox.worker.main()
#
# Startup
#   Main thread: start() creates the worker and starts the reader.
#     _send(..., "init") -------- stdin ---------> receive()
#                                                  initialize
#   Reader: _read_lines() <------ stdout --------- send("ready")
#     | put the complete reply line                stderr -> DEVNULL
#     v
#   _inbox (shared queue)
#     | get the line
#     v
#   Main thread: validate "ready" and return from start().
#
# Shutdown
#   Main thread: shutdown()
#     _send(..., "shutdown") ---- stdin ---------> receive()
#     _proc.wait()                                 return from main()
#     _stop() handles remaining processes and runs pipe cleanup.
#
#   Parent main thread              Parent reader thread
#   _reader_stop.set() -----------> Exit the loop on this event or EOF.
#   Close the stdin write end.      Close the stdout read end.
#   Wait for the reader (join).     Put b"" in _inbox and exit.
