"""Manage short-lived SWE-bench containers from the host agent."""

import subprocess

_PLATFORM = "linux/amd64"


def _docker(*args: str, timeout: float) -> str:
    """Run one Docker CLI command in a subprocess and return its stdout."""
    return subprocess.run(
        ["docker", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    ).stdout.strip()


def _image_name(image: str) -> str:
    if not image or image.startswith("-") or any(c.isspace() for c in image):
        raise ValueError("Invalid Docker image name")
    return image


def image_present(image: str) -> bool:
    """Check for a cached linux/amd64 image so the caller can skip pulling."""
    try:
        inspected_platform = _docker(
            "image",
            "inspect",
            f"--platform={_PLATFORM}",
            "--format",
            "{{.Os}}/{{.Architecture}}",
            _image_name(image),
            timeout=30,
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
        "pull", f"--platform={_PLATFORM}", _image_name(image), timeout=timeout
    )
