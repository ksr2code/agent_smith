"""T22 lifecycle tests. Real Docker tests use only their own container IDs.
T22 L783-807 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import os
import select
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest

import docker_env as env
from models import SWEBenchTaskInput

IMAGE = "debian:bookworm-slim"  # Locally cached image chosen for this test.

# The grader requires these four fields. The values here are test data.
TASK = SWEBenchTaskInput(
    instance_id="fixture",  # Task ID placeholder.
    problem_statement="",  # Lifecycle tests do not need an issue description.
    docker_image=IMAGE,  # Use the local test image to start the container.
    eval_script="",  # Lifecycle tests do not run the grader's script.
)
real = pytest.mark.skipif(
    os.getenv("T22_DOCKER_TESTS") != "1",
    reason="Set T22_DOCKER_TESTS=1 with the amd64 Debian fixture cached",
)


# image_present() always looks for linux/amd64.
# Each pair gives (mock Docker output, expected result from image_present).
@pytest.mark.parametrize(
    "platform, present",
    [
        ("linux/amd64", True),  # Docker reports the required platform.
        ("linux/arm64", False),  # Docker reports ARM64, so AMD64 is absent.
        ("/", False),  # Docker reports neither an OS nor an architecture.
    ],
)
def test_image_present_checks_the_local_platform(
    monkeypatch, platform, present
):
    """Verify that image_present() reports only a cached linux/amd64 image.

    Replace the Docker call with a mock that returns the given platform.
    Check that image_present() returns the expected Boolean and makes
    exactly one Docker inspect call with the expected arguments.
    """
    docker = Mock(return_value=platform)
    monkeypatch.setattr(env, "_docker", docker)
    assert env.image_present(IMAGE) is present
    docker.assert_called_once_with(
        "image",
        "inspect",
        "--platform=linux/amd64",
        "--format",
        "{{.Os}}/{{.Architecture}}",
        IMAGE,
        timeout=30,
    )


@pytest.mark.parametrize(
    "reason",
    [
        f"No such image: {IMAGE}",
        (
            f"image with reference {IMAGE} was found but does not provide "
            "the specified platform (linux/amd64)"
        ),
    ],
)
def test_image_present_reports_cache_miss(monkeypatch, reason):
    """Return False when Docker reports a missing image or platform.

    Mock inspect with each known cache-miss error and check that
    image_present() returns False.
    """
    error = subprocess.CalledProcessError(
        1,
        ["docker", "image", "inspect"],
        stderr=f"Error response from daemon: {reason}",
    )
    monkeypatch.setattr(env, "_docker", Mock(side_effect=error))
    assert env.image_present(IMAGE) is False


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("docker"),
        subprocess.TimeoutExpired("inspect", 30),
        subprocess.CalledProcessError(
            1, ["docker"], stderr="permission denied"
        ),
        subprocess.CalledProcessError(
            1, ["docker"], stderr="Cannot connect to the Docker daemon"
        ),
    ],
)
def test_image_present_propagates_docker_failures(monkeypatch, failure):
    """Pass unexpected Docker errors back to the caller.

    Mock a missing executable, timeout, permission error, or daemon error.
    Check that image_present() raises the original exception.
    """
    monkeypatch.setattr(env, "_docker", Mock(side_effect=failure))
    with pytest.raises(type(failure)) as caught:
        env.image_present(IMAGE)
    assert caught.value is failure


@real
def test_image_present_with_local_docker():
    """Check a cached image and an unknown image against real Docker.

    Expect True for the cached AMD64 Debian image and False for a
    randomly named image.
    """
    assert env.image_present(IMAGE)
    assert not env.image_present(f"agnt-smith-t22:{uuid4().hex}")


def test_pull(monkeypatch):
    """Build the AMD64 pull command with the requested timeout.

    Mock subprocess.run(). Check the Docker arguments, exit-code checking,
    and both the default 1800-second timeout and a 600-second override.
    """
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    for seconds in (1800, 600):
        env.pull_image(IMAGE, **({} if seconds == 1800 else {"timeout": 600}))
        assert run.call_args.args[0] == [
            "docker",
            "pull",
            "--platform=linux/amd64",
            IMAGE,
        ]
        assert run.call_args.kwargs["timeout"] == seconds
        assert run.call_args.kwargs["check"]


def test_sweep(monkeypatch, capsys):
    """Check how sweep selects and counts containers for removal.

    Freeze the clock and mock Docker's container list. Check the one-minute
    boundary, an unreadable timestamp, and a removal that times out.
    With a zero threshold, expect an attempt for every listed container.
    """

    # Use the usual datetime parser and make now() return a fixed time.
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            # cls is Clock. Build the fixed time in UTC (offset +00:00).
            return cls(2026, 12, 25, 13, 30, tzinfo=timezone.utc)

    # Make sweep() use 13:30 UTC as the current time.
    monkeypatch.setattr(env, "datetime", Clock)
    # Each row has a fake 64-character container ID and a creation time.
    rows = [
        # 14:28:59 at UTC+1 is 13:28:59 UTC, 61 s before 13:30:00.
        ("a" * 64, "2026-12-25 14:28:59 +0100 CET"),
        ("b" * 64, "unknown"),  # The creation time cannot be parsed.
        ("c" * 64, "2026-12-25 13:29:00 +0000 UTC"),  # Exactly 60 seconds.
        ("d" * 64, "2026-12-25 13:28:00 +0000 UTC"),  # 120 seconds old.
        ("e" * 64, "2026-12-25 13:29:01 +0000 UTC"),  # Only 59 seconds old.
    ]
    removed = []  # Removal attempts in order, including failed ones.

    # Each call gets its own args tuple. Index 0 is the Docker subcommand.
    def docker(*args, timeout):
        if args[0] == "ps":  # ps lists containers.
            assert "label=agent-smith=1" in args  # List project containers.
            assert "--no-trunc" in args and timeout == 30  # Full IDs, 30 s.
            return "\n".join(f"{key} {stamp}" for key, stamp in rows)
        # Removal args in order are rm, -f (force), and the container ID.
        assert args[:2] == ("rm", "-f")
        removed.append(args[2])  # Record the attempt before it can fail.
        # Simulate a removal timeout for the container ID starting with a.
        if args[2].startswith("a"):
            raise subprocess.TimeoutExpired("rm", timeout)
        return ""  # Simulate a successful removal for the other IDs.

    # Route sweep()'s Docker calls to the fake function above.
    monkeypatch.setattr(env, "_docker", docker)
    assert env.sweep(1) == 1  # a times out. Only d succeeds.
    assert removed == ["a" * 64, "d" * 64]  # Try a, then d.
    # Read stderr and check that some error text was printed for a.
    assert capsys.readouterr().err
    removed.clear()  # Empty the attempt log for the second sweep.
    assert env.sweep(0) == 4  # Skip the age check. a still fails.
    # Take the ID from each row. All five should be tried, including a.
    assert removed == [key for key, _ in rows]


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(),
        subprocess.TimeoutExpired("ps", 30),
        # Simulate docker ps failing with exit code 1.
        subprocess.CalledProcessError(1, ["docker", "ps"]),
    ],
)
def test_unavailable_daemon(monkeypatch, capsys, error):
    """Warn on startup but fail manual cleanup if Docker cannot list IDs.

    Mock a missing executable, a timeout, or a command failure. Check
    that the CLI never reports a successful cleanup in these cases.
    """
    monkeypatch.setattr(env, "_docker", Mock(side_effect=error))
    assert env.startup_sweep() == 0
    assert "Could not list containers" in capsys.readouterr().err

    monkeypatch.setattr(
        sys, "argv", ["docker_env", "sweep", "--older-than-minutes", "0"]
    )
    with pytest.raises(SystemExit) as caught:
        env.main()
    assert caught.value.code == 1
    output = capsys.readouterr()
    assert "Could not list containers" in output.err
    assert not output.out


def test_bad_arguments(monkeypatch):
    """Reject bad inputs before sending a command to Docker.

    Try a negative sweep threshold, a zero container lifetime, and an
    option-shaped image name. Expect ValueError and zero Docker calls.
    """
    docker = Mock()
    monkeypatch.setattr(env, "_docker", docker)
    # Negative sweep age.
    with pytest.raises(ValueError):
        env.sweep(-1)
    # Zero container lifetime.
    with pytest.raises(ValueError):
        env.start_instance_container(TASK, "run", 0)
    # Pull rejects option-like image names.
    with pytest.raises(ValueError):
        env.pull_image("--help")
    # Inspect rejects option-like image names.
    with pytest.raises(ValueError):
        env.image_present("--help")
    # No Docker calls.
    docker.assert_not_called()


def exists(cid):
    """Ask Docker whether it still has the container with this ID.

    A running or stopped container counts as present. If Docker lists
    the ID, return True. If the query succeeds with no match, return False.
    A failed query raises an error.
    """
    # Run docker ps and read the container IDs it prints.
    # -a includes stopped containers. -q prints only IDs.
    # --no-trunc keeps full IDs. --filter looks up cid.
    ids = subprocess.check_output(
        ["docker", "ps", "-aq", "--no-trunc", "--filter", f"id={cid}"],
        text=True,  # Read the output as text.
        timeout=5,  # Wait at most five seconds.
    )
    return cid in ids.splitlines()  # Look for the full ID in the output.


@real
def test_normal_exit_cleanup():
    """Check that atexit removes the container on normal Python exit."""
    script = """
import sys
import docker_env as env
from models import SWEBenchTaskInput
task = SWEBenchTaskInput.model_validate_json(sys.argv[1])
box = env.start_instance_container(task, sys.argv[2], 60)
print(box.id, flush=True)
"""
    cid = subprocess.check_output(
        [sys.executable, "-c", script, TASK.model_dump_json(), uuid4().hex],
        text=True,
        timeout=40,
    ).strip()
    assert len(cid) == 64
    assert not exists(cid)


@real
def test_start_exec_cleanup(tmp_path):
    """Start, use, and remove a real test container.

    Check its name, work directory, and environment. Copy in a file and
    read it back. Remove the container and verify Docker no longer lists it.
    """
    run_id = uuid4().hex  # Generate a random ID for this run.
    box = env.start_instance_container(TASK, run_id)  # Start real Docker.
    try:
        # The startup function uses the run ID to build the container name.
        assert box.name == "agent-smith-" + run_id
        assert box.exec(["pwd"]) == "/testbed"  # Check the working directory.
        # Read TESTBED_PATH from inside the container.
        assert box.exec(["printenv", "TESTBED_PATH"]) == "/testbed"
        script = tmp_path / "eval.sh"
        script.write_text("test data")  # Use plain text to test the copy.
        box.copy_in(script, "/eval.sh")
        # Copy the eval script (A) from the host into the container.
        # The task's original source code (B) is a separate file.
        # Read back the copied text to verify its contents.
        assert box.exec(["cat", "/eval.sh"]) == "test data"
        assert exists(box.id)  # Look up the Docker-assigned ID.
    finally:
        box.remove()  # Attempt cleanup even if an earlier assertion fails.
    assert not exists(box.id)  # Docker should no longer list this container.


@real
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_owner_exit(sig):
    """Check container cleanup after signaling its Python owner.

    SIGTERM: The owner's signal handler removes the container before exit.
    SIGKILL: The container's five-second timer ends it, then Docker removes it.

    Check the owner's exit status and confirm Docker no longer lists the
    container. The test expects cleanup to work without calling sweep().
    """
    # The child starts the container and waits for its parent to act.
    script = """
import sys
import docker_env as env
from models import SWEBenchTaskInput
task = SWEBenchTaskInput.model_validate_json(sys.argv[1])
box = env.start_instance_container(task, sys.argv[2], int(sys.argv[3]))
env.install_sigterm_handler([box])
print(box.id, flush=True)  # Tell the parent which container to check.
sys.stdin.readline()  # Wait for EOF or a signal.
"""
    sigkill_case = sig == signal.SIGKILL
    # Keep the timer brief for SIGKILL and out of the way for other cases.
    container_lifetime = 5 if sigkill_case else 60
    # Allow 30 s for Docker startup and 5 s for Python to report the ID.
    startup_wait = 35
    # Allow the SIGTERM handler's 5 s limit plus 1 s to exit.
    owner_exit_wait = 6
    # SIGKILL leaves a container that may still need its timer to end.
    container_removal_wait = 10 if sigkill_case else 2
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            TASK.model_dump_json(),
            uuid4().hex,
            str(container_lifetime),
        ],
        stdin=subprocess.PIPE,  # Keep the child waiting for a signal.
        stdout=subprocess.PIPE,  # Read the container ID here.
        text=True,
    ) as owner:
        cid = ""
        try:
            # Wait for the child to print its container ID.
            ready, _, _ = select.select([owner.stdout], [], [], startup_wait)
            assert ready
            cid = owner.stdout.readline().strip()
            assert cid and exists(cid)  # Confirm it exists before exit.
            # Send this test case's SIGTERM or SIGKILL to the child.
            owner.send_signal(sig)
            # Expect -9 for SIGKILL and 0 after the SIGTERM handler exits.
            expected = -signal.SIGKILL if sigkill_case else 0
            assert owner.wait(timeout=owner_exit_wait) == expected
            end = time.monotonic() + container_removal_wait
            # While the container still exists and time remains,
            # wait briefly, then check again.
            while exists(cid) and time.monotonic() < end:
                time.sleep(0.1)  # Poll every 100 ms until removal.
            assert not exists(cid)  # Verify removal before test teardown.
        finally:
            # Remove leftovers if the test fails before cleanup completes.
            if owner.poll() is None:
                owner.kill()
            if cid and exists(cid):
                subprocess.run(
                    ["docker", "rm", "-f", cid], check=False, timeout=10
                )


@real
def test_sweep_real_container(monkeypatch):
    """Sweep an expired container with an isolated label on real Docker.

    Check that sweep keeps a newly started container. Make sweep see the
    current time as two minutes later, then check that Docker removes it.
    """
    label = f"agent-smith-test={uuid4().hex}"
    monkeypatch.setattr(env, "LABEL", label)
    box = env.start_instance_container(TASK, uuid4().hex)

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(minutes=2)

    try:
        # sweep(1) removes containers older than 1 minute.
        assert env.sweep(1) == 0  # The new container is kept. Zero removed.
        assert exists(box.id)
        # Add 2 minutes to now() so this container is past the 1-minute limit.
        monkeypatch.setattr(env, "datetime", Later)
        assert env.sweep(1) == 1  # Same limit. One container removed.
        assert not exists(box.id)
    finally:
        # Example: _OWNED maps container ID "abc..." to its owner's PID.
        # If sweep removes "abc...", it clears that entry. We skip removal.
        # If "abc..." is still in _OWNED, box.remove() retries the removal.
        if box.id in env._OWNED:
            box.remove()


def test_sigterm_cleanup_budget(monkeypatch):
    """Cover the No -> SIGTERM branch of the container cleanup diagram.

    Call the registered handler directly. Simulate a timeout removing the
    first container and success removing the second. Check that the same
    handler tries both removals within its limits, then exits with code 0.
    """
    # Register two fake containers as owned by this process.
    boxes = [env.Container(c * 64, c) for c in "ab"]
    for box in boxes:
        monkeypatch.setitem(env._OWNED, box.id, os.getpid())
    # Capture the handler and the alarm setup. Keep pytest alive on exit.
    register = Mock()
    monkeypatch.setattr(signal, "signal", register)
    alarm = Mock()
    monkeypatch.setattr(signal, "alarm", alarm)
    monkeypatch.setattr(os, "_exit", Mock(side_effect=SystemExit(0)))
    # The handler loops over boxes in order. Each removal uses one result.
    docker = Mock(
        side_effect=[
            subprocess.TimeoutExpired("rm", 2),  # First call: a times out.
            "",  # Second call: b is removed successfully.
        ]
    )
    monkeypatch.setattr(env, "_docker", docker)
    env.install_sigterm_handler(boxes)
    # Read the registered function and call it in place of sending SIGTERM.
    handler = register.call_args.args[1]
    with pytest.raises(SystemExit) as caught:
        handler(signal.SIGTERM, None)
    assert caught.value.code == 0
    register.assert_any_call(signal.SIGTERM, signal.SIG_IGN)
    alarm.assert_called_once_with(5)  # Five-second exit alarm.
    # Both removals must be attempted in order, even after the timeout.
    assert [c.args for c in docker.call_args_list] == [
        ("rm", "-f", box.id) for box in boxes
    ]
    # Each Docker removal gets at most two seconds.
    assert all(0 < c.kwargs["timeout"] <= 2 for c in docker.call_args_list)


def test_container_operations(monkeypatch, tmp_path):
    """Check the Docker commands sent by the container wrappers.

    Call start_instance_container(), box.exec(), box.copy_in(), and
    box.remove(). Mock _docker() to check their command arguments without
    starting a real container.
    """
    # Supply a fake container ID and start with an empty ownership table.
    cid = "a" * 64
    docker = Mock(return_value=cid)
    monkeypatch.setattr(env, "_docker", docker)
    monkeypatch.setattr(env, "_OWNED", {})
    # 1. Start the box and check the returned name and Docker run flags.
    box = env.start_instance_container(TASK, "demo")
    assert box == env.Container(cid, "agent-smith-demo")
    args = docker.call_args.args
    assert args[0] == "run"
    assert "-d" in args
    assert "--pull=never" in args
    assert "--name=agent-smith-demo" in args
    assert "--env=TESTBED_PATH=/testbed" in args
    assert "--workdir=/testbed" in args
    assert "--label=agent-smith=1" in args
    assert "--rm" in args and "--entrypoint=timeout" in args
    assert "--platform=linux/amd64" in args
    assert args[-4:] == (IMAGE, "960", "sleep", "infinity")

    # 2. Run echo and check that "two words" stays one argument.
    box.exec(["echo", "two words"])
    docker.assert_called_with("exec", cid, "echo", "two words", timeout=30)

    # 3. Check the absolute host path and the container destination.
    script = tmp_path / "test script.sh"
    box.copy_in(script, "/eval.sh")
    docker.assert_called_with(
        "cp", str(script.resolve()), f"{cid}:/eval.sh", timeout=30
    )

    # 4. Remove the box and check the Docker command for its ID.
    assert box.remove()
    docker.assert_called_with("rm", "-f", cid, timeout=10)
    # Clear call history. A second remove must send no Docker command.
    docker.reset_mock()
    assert not box.remove()
    docker.assert_not_called()


def test_exit_retries_failed_removal_and_skips_foreign_pid(monkeypatch):
    """Retry an owned container at exit and skip foreign containers.

    Mock a removal timeout, then run exit cleanup. Check that the owned
    container's record is cleared after the retry and the other process's
    record remains.
    """
    box = env.Container("a" * 64, "demo")
    other = env.Container("b" * 64, "other")
    owners = {box.id: os.getpid(), other.id: os.getpid() + 1}
    monkeypatch.setattr(env, "_OWNED", owners)
    docker = Mock(side_effect=[subprocess.TimeoutExpired("rm", 10), ""])
    monkeypatch.setattr(env, "_docker", docker)
    assert not other.remove()
    # The other process owns this container. No Docker command was sent.
    docker.assert_not_called()
    assert not box.remove()
    assert box.id in owners
    env._cleanup()
    assert docker.call_count == 2
    # The last Docker call must remove our box with a five-second timeout.
    docker.assert_called_with("rm", "-f", box.id, timeout=5)
    assert list(owners) == [other.id]


def test_restore_sigterm_handler(monkeypatch):
    """Restore the original handler after the task finishes."""
    register = Mock(return_value=signal.SIG_DFL)
    monkeypatch.setattr(signal, "signal", register)
    restore = env.install_sigterm_handler([])
    restore()
    register.assert_called_with(signal.SIGTERM, signal.SIG_DFL)


def test_startup_sweep(monkeypatch):
    """Check that startup calls sweep(30) once and returns its count."""
    sweep = Mock(return_value=2)
    monkeypatch.setattr(env, "sweep", sweep)
    assert env.startup_sweep() == 2
    sweep.assert_called_once_with(30)


@pytest.mark.parametrize(
    "options, minutes", [([], 30), (["--older-than-minutes", "0"], 0)]
)
def test_sweep_cli(monkeypatch, capsys, options, minutes):
    """Check the default threshold and the explicit full cleanup option."""
    sweep = Mock(return_value=2)
    monkeypatch.setattr(env, "sweep", sweep)
    monkeypatch.setattr(sys, "argv", ["docker_env", "sweep", *options])
    env.main()
    sweep.assert_called_once_with(minutes, fail_on_list_error=True)
    assert "Removed 2" in capsys.readouterr().out


def test_sweep_cli_empty_list(monkeypatch, capsys):
    """Report zero removals when Docker successfully lists no containers."""
    monkeypatch.setattr(env, "_docker", Mock(return_value=""))
    monkeypatch.setattr(sys, "argv", ["docker_env", "sweep"])
    env.main()
    output = capsys.readouterr()
    assert output.out == "Removed 0 project containers\n"
    assert not output.err
