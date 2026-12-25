"""Manage short-lived SWE-bench containers from the host agent."""

import re
import subprocess
from dataclasses import dataclass

from models import SWEBenchTaskInput

LABEL = "agent-smith=1"
_PLATFORM = "linux/amd64"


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


@dataclass(frozen=True)
class Container:
    """Store the Docker container ID and the name of that same container."""

    id: str  # Full container ID returned by Docker.
    name: str  # Container name supplied to Docker with --name.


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
        "--name",  # Set a readable Docker container name.
        container_name,  # Use the name built from this run's ID.
        "--label",  # Add a label for finding project containers.
        LABEL,  # Mark this container as belonging to Agent Smith.
        "-e",  # Set an environment variable inside the container.
        "TESTBED_PATH=/testbed",  # Point tools at the task workspace.
        "-w",  # Set the container's working directory.
        "/testbed",  # Start commands in the task workspace.
        "--entrypoint",  # Override the image's default entrypoint.
        "timeout",  # Run the lifetime timer inside the container.
        _image_name(task.docker_image),  # Use the image from the task.
        str(selfdestruct_s),  # Pass the lifetime in seconds to timeout.
        "sleep",  # Keep the container idle while tools use it.
        "infinity",  # Let timeout determine when sleep ends.
        timeout=30,  # Wait up to 30 seconds for docker run to return.
    )
    # Docker returns a 64-character lowercase hex container ID, for example:
    # 0661a89bdcc126c9a7964d568c582a5d27ae7bbff5ebb7a67c364560a061cc9f
    if not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise RuntimeError("Docker returned an invalid container ID")
    return Container(id=container_id, name=container_name)
