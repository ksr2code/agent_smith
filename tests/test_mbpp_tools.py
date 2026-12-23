"""Tests for the MBPP run_tests tool (T11): grader-exact source
assembly, subprocess isolation, bounded capture and abandonment,
orphan cleanup.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import mcp_tools_mbpp
from mcp_tools_mbpp import _assemble, run_tests


def test_correct_code_passes() -> None:
    # Catches: a broken runner mislabeling a correct candidate.
    out = json.loads(
        run_tests("def f():\n    return 1\n", ["assert f() == 1"])
    )
    assert out == {"success": True, "output": ""}


def test_wrong_answer_fails() -> None:
    # Catches: exit code ignored or failure text lost.
    out = json.loads(
        run_tests("def f():\n    return 1\n", ["assert f() == 2"])
    )
    assert out["success"] is False
    assert "AssertionError" in out["output"]


def test_syntax_error_fails() -> None:
    # Catches: a candidate that cannot compile crashing the tool.
    out = json.loads(run_tests("def f(:\n", []))
    assert out["success"] is False
    assert "SyntaxError" in out["output"]


def test_embedded_nul_fails_like_invalid_source() -> None:
    # Catches: a NUL byte escaping the tool as a transport error.
    expected = {
        "success": False,
        "output": "ValueError: source code string cannot contain null bytes",
    }
    for kwargs in (
        {"code": "x = 1\x00", "test_list": []},
        {"code": "x = 1\n", "test_list": ["assert x == 1\x00"]},
    ):
        out = json.loads(run_tests(**kwargs))
        assert out == expected


def test_empty_code_fails_like_grader() -> None:
    # Catches: empty code short-circuiting instead of running the tests.
    out = json.loads(run_tests("", ["assert f() == 1"]))
    assert out["success"] is False
    assert "NameError" in out["output"]


def test_hanging_code_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a timeout that never kills the leader or wedges the call.
    monkeypatch.setattr(mcp_tools_mbpp, "TEST_TIMEOUT_S", 0.5)
    created = []
    real_popen = subprocess.Popen

    def recording_popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)  # type: ignore[arg-type]
        created.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    out = json.loads(run_tests("while True:\n    pass\n", []))
    assert out["success"] is False
    assert out["output"].startswith("timed out")
    assert created, "no Popen recorded"
    assert created[0].poll() is not None


def test_hanging_candidate_is_killed_and_reported() -> None:
    # Catches: a hung candidate outliving the cap, reported as a
    # success, or surviving the call as a stray process.
    marker = "mbpp-t4-hang-marker"
    code = f"import time\nprint({marker!r}, flush=True)\ntime.sleep(30)\n"
    started = time.monotonic()
    out = json.loads(run_tests(code, []))
    elapsed = time.monotonic() - started
    assert out["success"] is False
    assert out["output"].startswith("timed out after 10 seconds")
    assert elapsed < mcp_tools_mbpp.TEST_TIMEOUT_S + 5.0
    # The marker sits in the candidate's cmdline, so a survivor would
    # still show up in the process list.
    if sys.platform == "linux":
        listing = subprocess.run(
            ["ps", "-eo", "args"],
            capture_output=True,
            text=True,
            check=False,
        )
        # A failed ps must fail the test, not read as "no survivor".
        assert listing.returncode == 0
        assert marker not in listing.stdout, "candidate survived the call"


def test_imports_run_between_code_and_tests() -> None:
    # Catches: imports dropped or appended after the asserts.
    out = json.loads(
        run_tests("x = 2\n", ["assert x == math.pow(2, 1)"], ["import math"])
    )
    assert out == {"success": True, "output": ""}


def test_source_assembly_is_grader_exact() -> None:
    # Catches: assembly drifting from the grader's exact concatenation.
    assert _assemble("code", None, ["t1", "t2"]) == "code\nt1\nt2\n"
    assert _assemble("code", ["import math"], ["t1"]) == (
        "code\nimport math\nt1\n"
    )
    assert _assemble("code\n", None, ["t"]) == "code\n\nt\n"
    assert _assemble("code", None, ["t"]) == _assemble("code", [], ["t"])


def test_child_env_drops_api_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a case-sensitive filter leaking lowercase-named keys.
    monkeypatch.setenv("MY_API_KEY", "secret-value")
    monkeypatch.setenv("provider_api_key", "x")
    monkeypatch.setenv("MBPP_CONTROL_VAR", "keep")
    code = (
        "import os\n"
        "print([k for k in os.environ if 'API_KEY' in k.upper()])\n"
        "print(os.environ.get('MBPP_CONTROL_VAR'))\n"
    )
    out = json.loads(run_tests(code, []))
    assert out == {"success": True, "output": "[]\nkeep\n"}


def test_candidate_child_sees_no_api_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a real provider key leaking into the candidate child's
    # environment (the filter regresses or is bypassed).
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    code = (
        'import os\nprint([k for k in os.environ if "api_key" in k.lower()])\n'
    )
    out = json.loads(run_tests(code, []))
    assert out["success"] is True
    assert out["output"] == "[]\n"


def test_code_runs_in_separate_process() -> None:
    # Catches: candidate code executing inside the server process.
    out = json.loads(run_tests("import os\nprint(os.getpid())\n", []))
    assert out["success"] is True
    assert int(out["output"]) != os.getpid()


@pytest.mark.skipif(sys.platform != "linux", reason="process-group check")
def test_candidate_runs_in_its_own_process_group() -> None:
    # Catches: the candidate joining the server's process group, where
    # the tool's group kill would hit the server (or miss descendants).
    out = json.loads(
        run_tests("import os\nprint(os.getpgid(0) == os.getpid())\n", [])
    )
    assert out == {"success": True, "output": "True\n"}


def test_stdout_stderr_both_kept_in_order() -> None:
    # Catches: one stream dropped or the merged ordering scrambled.
    code = (
        "import sys\n"
        "print('one', flush=True)\n"
        "sys.stderr.write('two\\n')\n"
        "print('three', flush=True)\n"
    )
    out = json.loads(run_tests(code, []))
    assert out == {"success": True, "output": "one\ntwo\nthree\n"}


def test_output_keeps_last_2000_chars() -> None:
    # Catches: head-keeping or byte-mid cuts in the tail.
    code = (
        "import sys\n"
        "sys.stdout.write('a' * 1500)\n"
        "sys.stdout.write('b' * 1500)\n"
    )
    out = json.loads(run_tests(code, []))
    assert out["success"] is True
    assert out["output"] == "a" * 500 + "b" * 1500
    assert len(out["output"]) == 2000


def test_stdin_closed_to_candidate() -> None:
    # Catches: the candidate reading the server's MCP transport stdin.
    out = json.loads(run_tests("input()\nprint('no')\n", []))
    assert out["success"] is False
    assert "EOFError" in out["output"]


def test_unbounded_printer_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a runaway printer growing the server's memory.
    monkeypatch.setattr(mcp_tools_mbpp, "TEST_TIMEOUT_S", 0.5)
    out = json.loads(run_tests("while True: print('x' * 100000)\n", []))
    prefix = "timed out after 0.5 seconds"
    assert out["success"] is False
    assert out["output"].startswith(prefix)
    assert len(out["output"]) <= len(prefix) + 1 + 2000


def _proc_state(pid: int) -> str | None:
    """State letter from /proc, None once the process is gone."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("State:"):
                    return line.split()[1][0]
    except (FileNotFoundError, ProcessLookupError):
        # The pid can vanish between the liveness check and this read;
        # a vanished pid is exactly the "gone" outcome.
        return None
    return ""


def _alive(pid: int) -> bool:
    """True while pid is live; a zombie counts as gone."""
    state = _proc_state(pid)
    return state is not None and state != "Z"


@pytest.mark.skipif(sys.platform != "linux", reason="process-group check")
def test_no_orphan_processes_after_exit() -> None:
    # Catches: a candidate's descendants surviving the call.
    assert _alive(os.getpid()), "/proc is unreadable"
    code = (
        "import subprocess\n"
        "p = subprocess.Popen(['sleep', '30'])\n"
        "print(p.pid)\n"
    )
    out = json.loads(run_tests(code, []))
    assert out["success"] is True
    pid = int(out["output"].splitlines()[0])
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and _alive(pid):
        time.sleep(0.05)
    assert not _alive(pid), f"descendant {pid} survived the call"


@pytest.mark.skipif(sys.platform != "linux", reason="/proc check")
def test_zombie_is_not_a_survivor() -> None:
    # Catches: an exited, unreaped process reported as a survivor.
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and _proc_state(pid) != "Z":
            time.sleep(0.01)
        assert _proc_state(pid) == "Z"
        assert not _alive(pid)
    finally:
        os.waitpid(pid, 0)


@pytest.mark.parametrize(
    "code", ["print('done')\n", "while True:\n    pass\n"]
)
def test_candidate_is_reaped_after_the_call(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    # Catches: the server leaving its own child unreaped.
    monkeypatch.setattr(mcp_tools_mbpp, "TEST_TIMEOUT_S", 0.5)
    created: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def recording_popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)  # type: ignore[arg-type]
        created.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    json.loads(run_tests(code, []))
    assert len(created) == 1
    with pytest.raises(ChildProcessError):
        os.waitpid(created[0].pid, os.WNOHANG)


@pytest.mark.skipif(sys.platform != "linux", reason="process-group check")
def test_abandoned_capture_keeps_output_and_says_so(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a leaked session leader wiping the already-read output.
    monkeypatch.setattr(mcp_tools_mbpp, "DRAIN_GRACE_S", 0.3)
    pid_file = tmp_path / "leaked.pid"
    code = (
        "import os, subprocess\n"
        "child = subprocess.Popen(['sleep', '30'], start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "print(child.pid, flush=True)\n"
        "print('hello', flush=True)\n"
    )
    try:
        out = json.loads(run_tests(code, []))
    finally:
        if pid_file.exists():
            try:
                os.kill(
                    int(pid_file.read_text(encoding="utf-8")),
                    signal.SIGKILL,
                )
            except (ProcessLookupError, ValueError):
                pass
    assert out["success"] is True
    assert "hello" in out["output"]
    assert out["output"].endswith(mcp_tools_mbpp._ABANDONED_MARKER)


def test_group_killed_when_wait_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: an interrupt mid-wait orphaning the candidate process.
    created = []
    real_popen = subprocess.Popen

    def recording_popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)  # type: ignore[arg-type]
        created.append(proc)
        return proc

    real_wait = subprocess.Popen.wait
    raised = [False]

    def raising_wait(self: subprocess.Popen, timeout: object = None) -> int:
        if not raised[0]:
            raised[0] = True
            raise KeyboardInterrupt
        return real_wait(self, timeout)  # type: ignore[arg-type]

    monkeypatch.setattr(subprocess.Popen, "wait", raising_wait)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    survived: bool | None = None
    try:
        with pytest.raises(KeyboardInterrupt):
            run_tests("import time\ntime.sleep(30)\n", [])
        survived = created[0].poll() is None
    finally:
        for proc in created:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert survived is False, "the candidate survived the KeyboardInterrupt"


def test_group_killed_when_thread_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a failed reader start orphaning the candidate process.
    created = []
    real_popen = subprocess.Popen

    def recording_popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)  # type: ignore[arg-type]
        created.append(proc)
        return proc

    def broken_start(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", broken_start)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    survived: bool | None = None
    try:
        with pytest.raises(RuntimeError):
            run_tests("import time\ntime.sleep(30)\n", [])
        survived = created[0].poll() is None
    finally:
        for proc in created:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert survived is False, "the candidate survived a failed reader start"
