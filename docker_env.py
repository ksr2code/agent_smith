"""Manage short-lived SWE-bench containers from the host agent.
T22 L783-803 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import argparse
import atexit
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import FrameType

from models import SWEBenchTaskInput

LABEL = "agent-smith=1"
_STALE_MINUTES = 30
_PLATFORM = "linux/amd64"
# {CID (container ID): PID (Python process ID)}: records which Python
# process started each container so only that process can remove it here.
_OWNED: dict[str, int] = {}
_ERRORS = (OSError, subprocess.SubprocessError)


def _docker(*args: str, timeout: float) -> str:
    """Run one Docker CLI command in a subprocess and return its stdout."""
    return subprocess.run(
        ["docker", *args],  # Run Docker with the supplied CLI arguments.
        check=True,  # Raise an exception if Docker exits with an error.
        capture_output=True,  # Capture Docker's stdout and stderr.
        text=True,  # Read the captured output as strings.
        timeout=timeout,  # Limit how long Python waits for the CLI.
    ).stdout.strip()


def _image_name(image: str) -> str:
    if not image or image.startswith("-") or any(c.isspace() for c in image):
        raise ValueError("Invalid Docker image name")
    return image


def image_present(image: str) -> bool:
    """Check for a cached linux/amd64 image so the caller can skip pulling."""
    try:
        inspected_platform = _docker(
            "image",  # Use Docker's image commands.
            "inspect",  # Read local image metadata.
            f"--platform={_PLATFORM}",  # Select the linux/amd64 variant.
            "--format",  # Use the output template on the next line.
            "{{.Os}}/{{.Architecture}}",  # Print the OS and architecture.
            _image_name(image),  # Validate the image reference to inspect.
            timeout=30,  # Wait up to 30 seconds for the inspect command.
        )
    except subprocess.CalledProcessError as exc:
        message = (exc.stderr or "").lower()
        if (
            "no such image:" in message
            or "does not provide the specified platform" in message
        ):
            return False
        raise
    # Docker prints "/" when both platform fields are empty. Pull in that case.
    return inspected_platform == _PLATFORM


def pull_image(image: str, *, timeout: float = 1800) -> None:
    """Pull the linux/amd64 image within the supplied time budget."""
    _docker(
        "pull",  # Fetch the image from its registry.
        f"--platform={_PLATFORM}",  # Fetch the linux/amd64 variant.
        _image_name(image),  # Validate the image reference to pull.
        timeout=timeout,  # Limit how long Python waits for the pull.
    )


def _remove(cid: str, timeout: float) -> bool:
    try:
        _docker("rm", "-f", cid, timeout=timeout)
    except _ERRORS as exc:
        print(f"Could not remove container {cid}: {exc}", file=sys.stderr)
        return False  # Keep the ID for a later cleanup pass.
    _OWNED.pop(cid, None)  # Return None if the container ID is absent.
    return True


def startup_sweep() -> int:
    """Leave active runs alone by allowing more than the 960 s lifetime."""
    return sweep(_STALE_MINUTES)


def sweep(older_than_minutes: int, *, fail_on_list_error: bool = False) -> int:
    """Remove old labeled containers and return the number removed.

    On a listing error, warn and return zero unless the CLI asks us to
    propagate the failure with fail_on_list_error=True.
    """
    if older_than_minutes < 0:
        raise ValueError("Container age threshold must be non-negative")
    try:
        rows = _docker(
            "ps",
            "--all",
            "--filter",
            f"label={LABEL}",
            "--no-trunc",
            "--format",
            "{{.ID}} {{.CreatedAt}}",
            timeout=30,
        )
    except _ERRORS as exc:
        print(f"Could not list containers for cleanup: {exc}", file=sys.stderr)
        if fail_on_list_error:
            raise
        return 0

    now = datetime.now(timezone.utc)
    max_age = timedelta(minutes=older_than_minutes)
    removed = 0
    for row in rows.splitlines():
        cid, _, created_text = row.partition(" ")
        if not re.fullmatch(r"[0-9a-f]{64}", cid):
            continue
        if older_than_minutes > 0:
            # Docker gives "2026-12-25 14:59:09 +0100 CET".
            # Keep the first three fields: "2026-12-25 14:59:09 +0100".
            timestamp = " ".join(created_text.split()[:3])
            try:
                created = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S %z")
            except ValueError:
                continue
            age = now - created
            if age <= max_age:
                continue
        if _remove(cid, timeout=5):
            removed += 1
    return removed


@dataclass(frozen=True)
class Container:
    """Store the Docker container ID and the name of that same container."""

    id: str  # Full container ID returned by Docker.
    name: str  # Container name supplied to Docker with --name.

    def exec(self, argv: Sequence[str], *, timeout: float = 30) -> str:
        """Run a command in the container and return trimmed stdout."""
        return _docker(
            "exec",
            self.id,  # Reuse the container started for this task.
            *argv,  # Pass the command and its arguments separately.
            timeout=timeout,  # Limit how long Python waits for the CLI.
        )

    def copy_in(self, source: Path, destination: str) -> None:
        """Copy a file from the host into this container."""
        _docker(
            "cp",
            str(source.resolve()),  # Absolute path on the host.
            f"{self.id}:{destination}",  # Container ID and target path.
            timeout=30,  # Wait up to 30 seconds for the copy.
        )

    def remove(self) -> bool:
        """Remove this container only if this process started it."""
        if _OWNED.get(self.id) != os.getpid():
            return False
        return _remove(self.id, 10)


def start_instance_container(
    task: SWEBenchTaskInput, run_id: str, selfdestruct_s: int = 960
) -> Container:
    """Start a task container that exits and is removed after its timer."""
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", run_id):
        raise ValueError("Invalid run ID")
    if type(selfdestruct_s) is not int or selfdestruct_s <= 0:
        raise ValueError("Container lifetime must be a positive integer")
    container_name = f"agent-smith-{run_id}"
    container_id = _docker(
        "run",  # Create and start a container.
        f"--platform={_PLATFORM}",  # Run the linux/amd64 image variant.
        "--pull=never",  # Require the image to be available locally.
        "-d",  # Start in the background and print the container ID.
        "--rm",  # Automatically remove the container after it exits.
        f"--name={container_name}",  # Name the container for this run.
        f"--label={LABEL}",  # Tag Agent Smith containers for cleanup.
        "--env=TESTBED_PATH=/testbed",  # Set the container's testbed path.
        "--workdir=/testbed",  # Start commands in the task workspace.
        "--entrypoint=timeout",  # Start the container's timer.
        _image_name(task.docker_image),  # Use the image from the task.
        str(selfdestruct_s),  # Container runtime limit (default 960 s).
        "sleep",  # Keep the container idle while tools use it.
        "infinity",  # Let timeout determine when sleep ends.
        timeout=30,  # Python waits up to 30 s for the container ID.
    )
    # Docker returns a 64-character lowercase hex container ID, for example:
    # 0661a89bdcc126c9a7964d568c582a5d27ae7bbff5ebb7a67c364560a061cc9f
    if not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise RuntimeError("Docker returned an invalid container ID")
    _OWNED[container_id] = os.getpid()
    return Container(id=container_id, name=container_name)


@atexit.register
def _cleanup() -> None:
    """Clean up this process's remaining containers on normal exit.

    During a normal run, Container.remove() explicitly removes one container.
    SIGTERM cleanup is handled separately by the signal handler.
    SIGKILL cleanup relies on the container timer and Docker's --rm.
    """
    pid = os.getpid()
    # Snapshot the IDs because successful removals change _OWNED.
    # Try each owned ID once, even if an earlier remove() failed.
    for cid, owner_pid in list(_OWNED.items()):
        if owner_pid == pid:
            _remove(cid, timeout=5)


def install_sigterm_handler(
    containers: Iterable[Container],
) -> Callable[[], None]:
    """Remove the supplied containers when the main process gets SIGTERM."""
    boxes = tuple(containers)

    def terminate(signum: int, frame: FrameType | None) -> None:
        # Ignore repeated SIGTERM while cleanup is running.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # After 5 s, the alarm exits the Agent Smith main process.
        # Any remaining container exits on its own timer, then --rm removes it.
        signal.signal(signal.SIGALRM, lambda *_: os._exit(0))
        signal.alarm(5)
        deadline = time.monotonic() + 4
        try:
            for box in boxes:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if _OWNED.get(box.id) == os.getpid():
                    _remove(box.id, timeout=min(remaining, 2))
        finally:
            os._exit(0)

    previous = signal.signal(signal.SIGTERM, terminate)

    def restore() -> None:
        """Restore the previous handler when the task ends."""
        signal.signal(signal.SIGTERM, previous)

    return restore


def main() -> None:
    """Run a label-scoped sweep from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sweep"])
    parser.add_argument(
        "--older-than-minutes",
        type=int,
        default=_STALE_MINUTES,
        help="Default: 30 minutes. Use 0 to remove all labeled containers.",
    )
    args = parser.parse_args()
    if args.older_than_minutes < 0:
        parser.error("Age cannot be negative")
    try:
        removed = sweep(args.older_than_minutes, fail_on_list_error=True)
    except _ERRORS:
        # sweep() already reported the listing failure on stderr.
        raise SystemExit(1) from None
    print(f"Removed {removed} project containers")


if __name__ == "__main__":
    main()


# Container cleanup flow
#
#            [start_instance_container()]
#                         |
#                        / \
#                       /   \
#    < Can Agent Smith call container.remove() at task end? >
#                       \   /
#                        \ /
#                Yes /       \ No (Python exits first)
#                   v         v
#      [container.remove()]  [Exit fallbacks]
#        If still present --> |-- Python exits normally -> _cleanup()
#                              |-- SIGTERM -> signal handler
#                              `-- SIGKILL -> container timer -> Docker --rm
#
#      [Later sweep(): remove any expired, tagged containers still left]
