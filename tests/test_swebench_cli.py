"""Tests for the SWE-bench CLI (T24): the local (--no-docker) path.

Every server, manager, sandbox, loop and LLM is a fake — no Docker,
no network, no model call. The fake patterns follow
tests/test_mbpp_cli.py.
"""

import json
import os
import re
import shlex
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from mcp.types import CallToolResult, TextContent

import agent_swebench
from llm.client import LLMResponse
from mcp_client.manager import MCPClientError
from models import SolutionOutput, SWEBenchTaskInput
from sandbox.config import load_config

API_URL = "https://example.test/v1"
MODEL_NAME = "gemini-3.5-flash"
PATCH = (
    "diff --git a/sympy/core/expr.py b/sympy/core/expr.py\n"
    "--- a/sympy/core/expr.py\n"
    "+++ b/sympy/core/expr.py\n"
    "@@ -1 +1 @@\n"
    "-return 0\n"
    "+return 1\n"
)
EVAL_SCRIPT = "set -e\r\necho run-tests\r\n"
ENV_KEYS = ("AGENT_CONTAINER", "TESTBED_PATH", "EVAL_SCRIPT_PATH")

SWE_TASK = {
    "instance_id": "sympy__sympy-23534",
    "problem_statement": "The derivative is wrong for x = 0.",
    "docker_image": (
        "swebench/sweb.eval.x86_64.sympy_1776_sympy-23534:latest"
    ),
    "eval_script": EVAL_SCRIPT,
    "hints_text": "Check the value at zero.",
    "repo": "sympy/sympy",
}

MBPP_TASK = {
    "task_id": 11,
    "task_definition": (
        "Write a function add that returns the sum of two numbers."
    ),
    "function_definition": "def add(a, b):",
    "test_imports": [],
    "test_list": ["assert add(1, 2) == 3"],
}


def _write_task(tmp_path: Path) -> Path:
    path = tmp_path / "swe_task.json"
    path.write_text(json.dumps(SWE_TASK), encoding="utf-8")
    return path


def _models_payload() -> dict[str, object]:
    """A valid models config: the SWE-bench limits from models.json."""
    return {
        "models": [
            {
                "canonical": MODEL_NAME,
                "providers": {"google": MODEL_NAME},
            }
        ],
        "providers": [
            {
                "name": "google",
                "api_url": API_URL,
                "keys_env": ["GOOGLE_API_KEY"],
            }
        ],
        "limits": {
            "swebench": {
                "max_iterations": 30,
                "max_input_tokens": 300000,
                "max_output_tokens": 10000,
                "max_time_seconds": 900.0,
            }
        },
    }


def _write_models(tmp_path: Path) -> Path:
    path = tmp_path / "models.json"
    path.write_text(json.dumps(_models_payload()), encoding="utf-8")
    return path


def _argv(
    tmp_path: Path,
    output: Path,
    models_file: Path | None,
    *extra: str,
) -> list[str]:
    args = [
        "--task-file",
        str(tmp_path / "swe_task.json"),
        "--output",
        str(output),
        "--model-name",
        MODEL_NAME,
    ]
    if models_file is not None:
        args += ["--config", str(models_file)]
    args += list(extra)
    return args


def _load(output: Path) -> SolutionOutput:
    return SolutionOutput.model_validate_json(
        output.read_text(encoding="utf-8")
    )


def _text_result(text: str) -> CallToolResult:
    """A successful tool result carrying one text block."""
    return CallToolResult(
        content=[TextContent(type="text", text=text)], isError=False
    )


def _loop_budget_result(error: str) -> SolutionOutput:
    """The loop's budget-stop output: failed, solution still empty."""
    return SolutionOutput(
        task_id=SWE_TASK["instance_id"],
        benchmark="swebench",
        success=False,
        solution="",
        iterations=0,
        total_requests=0,
        total_input_tokens=0,
        total_output_tokens=0,
        total_time_seconds=900.0,
        steps=[],
        error=error,
    )


class FakeContainer:
    """The Container double T24 now receives: an explicit id, a
    distinct str (never usable as a docker ID), recording copy_in and
    remove — the receiver is recorded so a test can pin the very
    object that was started."""

    def __init__(
        self,
        calls: list[object],
        id: str = "c0ffee1234",
        on_remove: "Callable[[], None] | None" = None,
    ) -> None:
        self.id = id
        self._calls = calls
        self._on_remove = on_remove

    def __str__(self) -> str:
        return f"FakeContainer({self.id})"

    def copy_in(self, local_path: object, remote_path: str) -> None:
        self._calls.append(("copy_in", self, local_path, remote_path))

    def remove(self) -> None:
        self._calls.append(("remove", self))
        if self._on_remove is not None:
            self._on_remove()


class FakeDocker:
    """A docker_env double: records every call, never touches Docker."""

    def __init__(
        self,
        output: Path,
        *,
        image_present: bool = True,
        pull_error: Exception | None = None,
        sweep_error: Exception | None = None,
        clock: "_ScriptedClock | None" = None,
        advance: "dict[str, float] | None" = None,
    ) -> None:
        self.calls: list[object] = []
        self.artifact_at_remove: bool | None = None
        self.container = FakeContainer(
            self.calls, on_remove=self._note_removal
        )
        self.output = output
        self._image_present = image_present
        self._pull_error = pull_error
        self._sweep_error = sweep_error
        self._clock = clock
        self._advance = advance or {}
        self.run_id: str | None = None

    def _note_removal(self) -> None:
        self.artifact_at_remove = self.output.exists()

    def _tick(self, name: str) -> None:
        """Advance the injected clock when the test scripted it."""
        if self._clock is not None and name in self._advance:
            self._clock.advance(self._advance[name])

    def startup_sweep(self) -> None:
        self.calls.append(("startup_sweep",))
        self._tick("startup_sweep")
        if self._sweep_error is not None:
            raise self._sweep_error

    def image_present(self, image: str) -> bool:
        self.calls.append(("image_present", image))
        self._tick("image_present")
        return self._image_present

    def pull_image(self, image: str, timeout: float) -> None:
        self.calls.append(("pull_image", image, timeout))
        self._tick("pull_image")
        if self._pull_error is not None:
            raise self._pull_error

    def start_instance_container(
        self, task: object, run_id: str, selfdestruct_s: int
    ) -> object:
        self.calls.append(
            ("start_instance_container", task, run_id, selfdestruct_s)
        )
        self.run_id = run_id
        return self.container

    def install_sigterm_handler(self, containers: list[object]) -> object:
        self.calls.append(("install_sigterm_handler", list(containers)))

        def restore() -> None:
            self.calls.append(("restore",))

        return restore

    def names(self) -> list[str]:
        return [str(call[0]) for call in self.calls]


def _temp_leftovers() -> set[Path]:
    """The agent_swebench temp dirs currently on the machine."""
    return set(Path(tempfile.gettempdir()).glob("agent_swebench_*"))


def _wire_docker(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    outcome: object,
    fake: FakeDocker,
) -> dict[str, object]:
    """Wire the full fake stack plus the container seam."""
    evidence = _wire_happy_stack(monkeypatch, output, outcome)
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    return evidence


def _llm_class(init_log: list[dict[str, object]]) -> type:
    """An LLMClient double: records init args, never generates."""

    class ScriptedLLM:
        def __init__(
            self,
            models_json: object,
            provider_url: str | None = None,
            provider: str | None = None,
            **kwargs: object,
        ) -> None:
            init_log.append(
                {"provider_url": provider_url, "provider": provider}
            )

        def generate(
            self,
            messages: object,
            model: str,
            stop: object = None,
            max_tokens: object = None,
            *,
            deadline: object = None,
        ) -> object:
            raise AssertionError("the loop was faked; no LLM call expected")

    return ScriptedLLM


def _manager_class(
    calls: list[str],
    saved_at_teardown: list[bool],
    env_at_connect: dict[str, object],
    output: Path,
    tool_calls: list[object],
    tool_result: object = None,
    tool_timeouts: "list[float | None] | None" = None,
) -> type:
    """An MCPClientManager double: no session; records the env the
    server would have seen at connect, plus the bytes of the file
    named by EVAL_SCRIPT_PATH at that moment. call_tool records its
    (name, arguments) — and the timeout keyword when a recorder is
    given — and returns the canned tool_result, or raises it when it
    is an exception. close() records whether the artifact was already
    on disk — the save must precede the teardown.
    """

    class RecordingManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            env_at_connect["command"] = command
            for key in ENV_KEYS:
                env_at_connect[key] = os.environ.get(key)
            script = env_at_connect["EVAL_SCRIPT_PATH"]
            # In docker mode the path names the IN-CONTAINER copy and
            # has no host file to read.
            if script is not None and Path(str(script)).exists():
                env_at_connect["eval_bytes"] = Path(str(script)).read_bytes()

        def list_tools(self) -> list[object]:
            return []

        def list_resources(self) -> list[object]:
            return []

        def list_prompts(self) -> list[object]:
            return []

        def call_tool(
            self,
            name: str,
            arguments: object,
            timeout: "float | None" = None,
        ) -> object:
            tool_calls.append((name, arguments))
            if tool_timeouts is not None:
                tool_timeouts.append(timeout)
            if isinstance(tool_result, BaseException):
                raise tool_result
            return tool_result

        def close(self) -> None:
            calls.append("close")
            saved_at_teardown.append(output.exists())

    return RecordingManager


def _sandbox_class(
    calls: list[str],
    saved_at_teardown: list[bool],
    output: Path,
) -> type:
    """A SandboxProcess double: no worker; records the teardown."""

    class RecordingSandbox:
        def __init__(
            self, cfg: object, tools: object, dispatcher: object
        ) -> None:
            pass

        def shutdown(self) -> None:
            calls.append("shutdown")
            saved_at_teardown.append(output.exists())

    return RecordingSandbox


def _loop_class(
    outcome: object,
    loop_init: list[object],
    loop_run: list[tuple[str, object]],
    clock: "_ScriptedClock | None" = None,
    advance: float = 0.0,
) -> type:
    """An AgentLoop double: records init/run args. None means a
    successful run whose SolutionOutput is built from the run args, so
    the test can prove what the CLI fed the loop reached the saved
    artifact; an exception is raised; a SolutionOutput is returned
    verbatim (the rescue tests feed it budget-stop results). When a
    clock is given with an advance, run() consumes that much time —
    the setup between entry and the loop start stays scripted.
    """

    class FakeLoop:
        def __init__(
            self,
            llm: object,
            sbx: object,
            manual: object,
            limits: object,
            model: object,
            final_validator: object = None,
            **kwargs: object,
        ) -> None:
            loop_init.append(final_validator)

        def run(
            self, task_prompt: str, benchmark: str, task_id: object
        ) -> SolutionOutput:
            loop_run.append((benchmark, task_id))
            if clock is not None and advance:
                clock.advance(advance)
            if isinstance(outcome, BaseException):
                raise outcome
            if outcome is not None:
                return outcome
            return SolutionOutput(
                task_id=str(task_id),
                benchmark=benchmark,
                success=True,
                solution=PATCH,
                iterations=1,
                total_requests=1,
                total_input_tokens=10,
                total_output_tokens=5,
                total_time_seconds=1.0,
                steps=[],
            )

    return FakeLoop


def _local_testbed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The precondition of the local mode: an existing TESTBED_PATH."""
    testbed = tmp_path / "testbed"
    testbed.mkdir()
    monkeypatch.setenv("TESTBED_PATH", str(testbed))
    return testbed


def _no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tripwire: server_command() must never run for an input error."""
    monkeypatch.setattr(
        agent_swebench,
        "server_command",
        lambda: (_ for _ in ()).throw(
            AssertionError("server started before inputs were validated")
        ),
    )


def _no_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tripwire: the manager must never be constructed before the
    inputs are validated."""
    monkeypatch.setattr(
        agent_swebench,
        "MCPClientManager",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("manager constructed before inputs were validated")
        ),
    )


def _wire_happy_stack(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    outcome: object,
    tool_result: object = None,
    clock: "_ScriptedClock | None" = None,
    advance: float = 0.0,
) -> dict[str, object]:
    """Install the LLM, manager, sandbox and loop fakes; return the
    recorded evidence: the connect-env, the teardown call order, the
    per-call artifact-on-disk flag, the loop's init/run args, the
    manager's tool calls and their timeouts."""
    calls: list[str] = []
    saved: list[bool] = []
    env_at_connect: dict[str, object] = {}
    loop_init: list[object] = []
    loop_run: list[tuple[str, object]] = []
    tool_calls: list[object] = []
    tool_timeouts: list[float | None] = []
    monkeypatch.setattr(agent_swebench, "LLMClient", _llm_class([]))
    monkeypatch.setattr(
        agent_swebench,
        "MCPClientManager",
        _manager_class(
            calls,
            saved,
            env_at_connect,
            output,
            tool_calls,
            tool_result,
            tool_timeouts,
        ),
    )
    monkeypatch.setattr(
        agent_swebench,
        "SandboxProcess",
        _sandbox_class(calls, saved, output),
    )
    monkeypatch.setattr(
        agent_swebench,
        "AgentLoop",
        _loop_class(outcome, loop_init, loop_run, clock, advance),
    )
    return {
        "calls": calls,
        "saved": saved,
        "env": env_at_connect,
        "loop_init": loop_init,
        "loop_run": loop_run,
        "tool_calls": tool_calls,
        "tool_timeouts": tool_timeouts,
    }


class _ScriptedClock:
    """Deterministic monotonic clock standing in for time.monotonic."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ExecResult:
    """One scripted sandbox outcome for the real-loop tests."""

    def __init__(
        self,
        status: str,
        stdout: str = "",
        error: str | None = None,
        final_answer: str | None = None,
    ) -> None:
        self.status = status
        self.stdout = stdout
        self.error = error
        self.final_answer = final_answer


class _RealLLM:
    """Scripted model for the real AgentLoop: pops responses, records
    every deadline kwarg it is called with."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.deadlines: list[object] = []

    def generate(
        self,
        messages: object,
        model: str,
        stop: object = None,
        max_tokens: object = None,
        *,
        deadline: object = None,
    ) -> object:
        self.deadlines.append(deadline)
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _RealSandbox:
    """Scripted sandbox for the real AgentLoop: pops outcomes and
    records the teardown."""

    def __init__(
        self,
        results: list[object],
        clock: "_ScriptedClock | None" = None,
        calls: "list[str] | None" = None,
    ) -> None:
        self._results = list(results)
        self._clock = clock
        self._calls = calls if calls is not None else []

    def execute(self, code: str, *, task_deadline: float) -> object:
        item = self._results.pop(0)
        if self._clock is not None:
            self._clock.advance(1.0)  # one scripted step of work
        if isinstance(item, BaseException):
            raise item
        return item

    def shutdown(self) -> None:
        self._calls.append("shutdown")


def _llm_response(text: str) -> LLMResponse:
    """A minimal honest-looking completion carrying a code block."""
    return LLMResponse(
        text=text,
        input_tokens=100,
        output_tokens=20,
        request_time_ms=1.0,
        retries=0,
        api_url=API_URL,
        model_name=MODEL_NAME,
        finish_reason="stop",
        usage_raw={},
    )


def _wire_real_loop(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    responses: list[object],
    results: list[object],
    clock: _ScriptedClock,
    tool_result: object = None,
) -> dict[str, object]:
    """The manager and sandbox doubles with the REAL AgentLoop kept:
    a scripted model (its deadline kwargs recorded) and scripted
    sandbox outcomes, all on an injected clock. The docker seam stays
    open — wire FakeDocker separately when needed."""
    calls: list[str] = []
    saved: list[bool] = []
    env_at_connect: dict[str, object] = {}
    tool_calls: list[object] = []
    tool_timeouts: list[float | None] = []
    llm = _RealLLM(responses)
    sandbox = _RealSandbox(results, clock, calls)
    monkeypatch.setattr(agent_swebench, "LLMClient", lambda *a, **k: llm)
    monkeypatch.setattr(
        agent_swebench,
        "MCPClientManager",
        _manager_class(
            calls,
            saved,
            env_at_connect,
            output,
            tool_calls,
            tool_result,
            tool_timeouts,
        ),
    )
    monkeypatch.setattr(
        agent_swebench,
        "SandboxProcess",
        lambda cfg, tools, dispatcher: sandbox,
    )
    monkeypatch.setattr(time, "monotonic", clock)
    return {
        "calls": calls,
        "saved": saved,
        "env": env_at_connect,
        "llm": llm,
        "sandbox": sandbox,
        "tool_calls": tool_calls,
        "tool_timeouts": tool_timeouts,
    }


def test_local_happy_path_writes_the_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: broken CLI wiring — the saved artifact must be a valid
    # SolutionOutput carrying the loop's patch under the swebench
    # benchmark, with no final validator, teardown after the save, and
    # nothing on stdout.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(monkeypatch, output, None)
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.benchmark == "swebench"
    assert sol.task_id == SWE_TASK["instance_id"]
    assert sol.success is True
    assert sol.solution == PATCH
    assert evidence["calls"] == ["shutdown", "close"]
    assert evidence["saved"] == [True, True]
    # The loop ran on the swebench benchmark under the instance id,
    # with no final validator (SWE-bench submits the patch itself).
    assert evidence["loop_run"] == [("swebench", SWE_TASK["instance_id"])]
    assert evidence["loop_init"] == [None]
    command = evidence["env"]["command"]
    assert command is not None and "mcp_tools_swebench.py" in command
    assert capsys.readouterr().out == ""


def test_eval_script_is_written_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a text-mode rewrite "fixing" the \r characters — the
    # grader runs the script exactly as dumped, so the file the server
    # saw at EVAL_SCRIPT_PATH must match the task byte for byte.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(monkeypatch, output, None)
    assert "\r\n" in SWE_TASK["eval_script"]
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    written = evidence["env"]["EVAL_SCRIPT_PATH"]
    assert written is not None
    assert Path(str(written)).name == "eval.sh"
    # The file must still exist while the server connects, and match
    # the dump byte for byte (the raw \r survives).
    assert evidence["env"]["eval_bytes"] == EVAL_SCRIPT.encode("utf-8")


def test_local_environment_during_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a leaked AGENT_CONTAINER switching the server into
    # docker mode, a missing EVAL_SCRIPT_PATH at connect, or the
    # caller's environment left modified after the run.
    testbed = tmp_path / "testbed"
    testbed.mkdir()
    monkeypatch.setenv("AGENT_CONTAINER", "x")
    monkeypatch.setenv("TESTBED_PATH", str(testbed))
    previous_eval = str(tmp_path / "previous_eval.sh")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", previous_eval)
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    evidence = _wire_happy_stack(monkeypatch, output, None)
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    env = evidence["env"]
    # During the connect: no AGENT_CONTAINER, the temp eval script,
    # the caller's testbed.
    assert env["AGENT_CONTAINER"] is None
    eval_at_connect = env["EVAL_SCRIPT_PATH"]
    assert eval_at_connect is not None
    assert eval_at_connect != previous_eval
    assert Path(str(eval_at_connect)).name == "eval.sh"
    assert env["TESTBED_PATH"] == str(testbed)
    # After the run: everything back to its previous state.
    assert os.environ["AGENT_CONTAINER"] == "x"
    assert os.environ["EVAL_SCRIPT_PATH"] == previous_eval
    assert os.environ["TESTBED_PATH"] == str(testbed)


def test_environment_keys_absent_before_stay_absent_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: restore-by-pop leaking a key that was ABSENT before the
    # run — after the run both channel keys must be absent again.
    monkeypatch.delenv("AGENT_CONTAINER", raising=False)
    monkeypatch.delenv("EVAL_SCRIPT_PATH", raising=False)
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    _wire_happy_stack(monkeypatch, output, None)
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    assert "AGENT_CONTAINER" not in os.environ
    assert "EVAL_SCRIPT_PATH" not in os.environ


def test_server_command_names_the_swebench_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unquoted or MBPP-pointing command line — the manager
    # shlex-splits the line, so a space in either path must survive
    # and the script must be mcp_tools_swebench.py next to the module.
    spaced_dir = tmp_path / "re po dir"
    monkeypatch.setattr(
        agent_swebench,
        "__file__",
        str(spaced_dir / "agent_swebench.py"),
    )
    assert shlex.split(agent_swebench.server_command()) == [
        sys.executable,
        str(spaced_dir.resolve() / "mcp_tools_swebench.py"),
    ]


def test_mbpp_dump_is_refused_before_anything_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: an MBPP dump accepted by the SWE-bench CLI — the task_id
    # dispatch is refused with one agent_swebench: line before any
    # server or manager exists.
    mbpp_path = tmp_path / "mbpp_task.json"
    mbpp_path.write_text(json.dumps(MBPP_TASK), encoding="utf-8")
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    _no_manager(monkeypatch)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--task-file", str(mbpp_path))
    )
    assert code == 1
    captured = capsys.readouterr()
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1, captured.err
    assert lines[0].startswith("agent_swebench:")
    assert "not a SWE-bench task" in captured.err
    assert not output.exists()


def test_missing_swebench_limits_exit_1_before_anything_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a config without limits.swebench reaching the run —
    # refused with one line before any server starts.
    _write_task(tmp_path)
    broken = tmp_path / "models_bad.json"
    broken.write_text(
        json.dumps({**_models_payload(), "limits": {"mbpp": {}}}),
        encoding="utf-8",
    )
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    _no_manager(monkeypatch)
    code = agent_swebench.main(_argv(tmp_path, output, broken))
    assert code == 1
    captured = capsys.readouterr()
    assert "limits.swebench" in captured.err
    assert not output.exists()


def test_local_mode_needs_an_existing_testbed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a local run whose TESTBED_PATH is unset or names a file
    # — refused before any server, manager or client is constructed.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    _no_manager(monkeypatch)
    monkeypatch.setattr(
        agent_swebench,
        "LLMClient",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("client built before inputs were validated")
        ),
    )
    not_a_dir = tmp_path / "just_a_file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    for broken in (None, str(not_a_dir)):
        if broken is None:
            monkeypatch.delenv("TESTBED_PATH", raising=False)
        else:
            monkeypatch.setenv("TESTBED_PATH", broken)
        code = agent_swebench.main(_argv(tmp_path, output, models_file))
        assert code == 1, broken
        captured = capsys.readouterr()
        lines = captured.err.strip().splitlines()
        assert len(lines) == 1, (broken, captured.err)
        assert lines[0].startswith("agent_swebench:")
        assert "TESTBED_PATH" in lines[0]
        assert not output.exists()


def test_interrupt_writes_a_failed_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a Ctrl+C mid-run losing the artifact, skipping the
    # teardown, or leaking the eval-script temp directory.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(monkeypatch, output, KeyboardInterrupt())
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.benchmark == "swebench"
    assert sol.task_id == SWE_TASK["instance_id"]
    # The save precedes BOTH teardown calls.
    assert evidence["calls"] == ["shutdown", "close"]
    assert evidence["saved"] == [True, True]
    eval_path = evidence["env"]["EVAL_SCRIPT_PATH"]
    assert eval_path is not None
    assert not Path(str(eval_path)).exists()
    assert not Path(str(eval_path)).parent.exists()


def test_teardown_runs_after_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a loop crash treated as an unhandled error — the failed
    # artifact must name the failure and the teardown must still run.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(monkeypatch, output, RuntimeError("boom"))
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "boom" in sol.error
    assert evidence["calls"] == ["shutdown", "close"]
    assert evidence["saved"] == [True, True]
    eval_path = evidence["env"]["EVAL_SCRIPT_PATH"]
    assert eval_path is not None
    assert not Path(str(eval_path)).parent.exists()


@pytest.mark.parametrize(
    "budget_error",
    [
        "Budget exhausted: input tokens",
        "Budget exceeded: hard time limit",
    ],
    ids=["verdict", "hard-overrun"],
)
def test_rescue_keeps_success_false_and_the_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    budget_error: str,
) -> None:
    # Catches: a budget outcome losing its partial patch — get_patch
    # must run through the manager, the patch must land in the
    # artifact, success must STAY False and the budget error must gain
    # the exact suffix. Covers both budget prefixes (N3).
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(
        monkeypatch,
        output,
        _loop_budget_result(budget_error),
        _text_result(PATCH),
    )
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == PATCH
    suffix = (
        "; partial patch captured from the testbed after the budget ran out"
    )
    assert sol.error == budget_error + suffix
    assert evidence["tool_calls"] == [("get_patch", {})]


def test_rescue_refuses_a_patch_without_diff_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a clean tree ("No changes detected") accepted as a
    # patch — without the "diff --git" marker the result must stay
    # untouched and unsuffixed.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(
        monkeypatch,
        output,
        _loop_budget_result("Budget exhausted: input tokens"),
        _text_result("No changes detected"),
    )
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == ""
    assert sol.error == "Budget exhausted: input tokens"
    # The call happened; its text was refused as the non-patch it is.
    assert evidence["tool_calls"] == [("get_patch", {})]


def test_provider_failure_is_not_rescued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the rescue widening past the budget outcomes — a
    # provider failure is never rescued, get_patch is never called.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(
        monkeypatch,
        output,
        _loop_budget_result("provider exploded: 502 bad gateway"),
        _text_result(PATCH),
    )
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == ""
    assert sol.error == "provider exploded: 502 bad gateway"
    assert evidence["tool_calls"] == []


def test_crash_is_not_rescued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the rescue reaching the failed-solution path — a crash
    # is not a budget outcome, even with a patch waiting on the server.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(
        monkeypatch, output, RuntimeError("boom"), _text_result(PATCH)
    )
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error == "boom"
    assert sol.solution == ""
    assert evidence["tool_calls"] == []


def test_non_empty_solution_is_not_rescued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the rescue overwriting a solution the loop already had
    # — only an EMPTY solution may be replaced.
    budget = _loop_budget_result("Budget exhausted: input tokens")
    budget.solution = "def add(a, b):\n    return a + b"
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(
        monkeypatch, output, budget, _text_result(PATCH)
    )
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == "def add(a, b):\n    return a + b"
    assert sol.error == "Budget exhausted: input tokens"
    assert evidence["tool_calls"] == []


def test_rescue_survives_a_dead_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a failed get_patch call crashing the CLI or corrupting
    # the artifact — the original budget error is kept verbatim, the
    # exit stays 0.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    evidence = _wire_happy_stack(
        monkeypatch,
        output,
        _loop_budget_result("Budget exhausted: input tokens"),
        MCPClientError("session is dead"),
    )
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == ""
    assert sol.error == "Budget exhausted: input tokens"
    # The rescue was attempted through the manager and swallowed.
    assert evidence["tool_calls"] == [("get_patch", {})]


def test_docker_happy_path_call_order_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a wrong or missing container step, a wrong order, a
    # leaked container or temp directory — the docker path must run
    # the ruled calls in order and clean up everything afterwards.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    fake = FakeDocker(output)
    _wire_docker(monkeypatch, output, None, fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is True
    assert sol.solution == PATCH
    assert fake.names() == [
        "startup_sweep",
        "image_present",
        "start_instance_container",
        "install_sigterm_handler",
        "copy_in",
        "remove",
        "restore",
    ]
    assert fake.calls[0] == ("startup_sweep",)
    assert fake.calls[1] == ("image_present", SWE_TASK["docker_image"])
    started_task = fake.calls[2][1]
    assert isinstance(started_task, SWEBenchTaskInput)
    assert started_task.instance_id == SWE_TASK["instance_id"]
    run_id = fake.calls[2][2]
    assert run_id == fake.run_id
    assert re.fullmatch(
        rf"{re.escape(SWE_TASK['instance_id'])}-[0-9]+", str(run_id)
    )
    assert fake.calls[2][3] == 960
    assert fake.calls[3] == ("install_sigterm_handler", [fake.container])
    copied = fake.calls[4]
    # The eval script is copied through the SAME container object the
    # runtime started (the T22 Container API).
    assert copied[1] is fake.container
    assert Path(str(copied[2])).name == "eval.sh"
    assert copied[3] == "/eval.sh"
    # The copied file was the temp eval script; its directory is gone.
    temp_dir = Path(str(copied[2])).parent
    assert temp_dir != tmp_path
    assert not temp_dir.exists()
    assert fake.calls[5] == ("remove", fake.container)
    assert fake.calls[6] == ("restore",)
    assert fake.artifact_at_remove is True  # removed after the save
    assert capsys.readouterr().out == ""


def test_docker_environment_during_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the docker env channel dropped or misvalued — the
    # server must see the container, /testbed and the in-container
    # eval script; the caller's env must be restored afterwards.
    monkeypatch.setenv("AGENT_CONTAINER", "x")
    monkeypatch.setenv("TESTBED_PATH", "previous-testbed")
    previous_eval = str(tmp_path / "previous_eval.sh")
    monkeypatch.setenv("EVAL_SCRIPT_PATH", previous_eval)
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    fake = FakeDocker(output)
    evidence = _wire_docker(monkeypatch, output, None, fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    env = evidence["env"]
    # connect_stdio must see the EXACT container id (the docker CLI
    # form), never the object's dataclass-style representation.
    assert env["AGENT_CONTAINER"] == fake.container.id
    assert env["AGENT_CONTAINER"] != str(fake.container)
    assert env["TESTBED_PATH"] == "/testbed"
    assert env["EVAL_SCRIPT_PATH"] == "/eval.sh"
    # After the run: everything back to its previous state.
    assert os.environ["AGENT_CONTAINER"] == "x"
    assert os.environ["TESTBED_PATH"] == "previous-testbed"
    assert os.environ["EVAL_SCRIPT_PATH"] == previous_eval


def test_pull_timeout_writes_an_honest_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a pull failure crashing the CLI, starting a container
    # anyway, leaking the temp directory, or hiding the cause.
    image = SWE_TASK["docker_image"]
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    fake = FakeDocker(
        output,
        image_present=False,
        pull_error=TimeoutError(f"pull of {image} timed out"),
    )
    _wire_docker(monkeypatch, output, None, fake)
    before = _temp_leftovers()
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == ""
    assert sol.error is not None and image in sol.error
    assert fake.names() == ["startup_sweep", "image_present", "pull_image"]
    assert fake.calls[2] == ("pull_image", image, 600)
    assert _temp_leftovers() == before  # the temp directory is gone


def test_container_is_removed_when_the_loop_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a failed run leaking the container or skipping the
    # sigterm uninstall — the cleanup runs after the save, on every
    # outcome.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    fake = FakeDocker(output)
    _wire_docker(monkeypatch, output, RuntimeError("boom"), fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error == "boom"
    assert fake.names() == [
        "startup_sweep",
        "image_present",
        "start_instance_container",
        "install_sigterm_handler",
        "copy_in",
        "remove",
        "restore",
    ]
    assert fake.calls[5] == ("remove", fake.container)
    assert fake.calls[6] == ("restore",)
    assert fake.artifact_at_remove is True


def test_missing_docker_env_is_an_honest_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a missing or broken docker_env module crashing the CLI
    # — an honest failed solution, exit 0, no traceback (N12).
    def broken_runtime() -> ModuleType:
        raise ImportError("no docker_env module")

    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    evidence = _wire_happy_stack(monkeypatch, output, None)
    monkeypatch.setattr(agent_swebench, "container_runtime", broken_runtime)
    before = _temp_leftovers()
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "no docker_env" in sol.error
    assert evidence["tool_calls"] == []
    env = evidence["env"]
    assert env.get("command") is None  # no server was connected
    assert _temp_leftovers() == before  # the temp directory is gone


def test_a_failing_sweep_does_not_stop_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: sweep hygiene stopping the run — the failure is
    # reported on stderr and everything else proceeds, and cleans up.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    fake = FakeDocker(output, sweep_error=RuntimeError("sweep exploded"))
    _wire_docker(monkeypatch, output, None, fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "sweep" in captured.err
    sol = _load(output)
    assert sol.success is True
    assert sol.solution == PATCH
    assert fake.names() == [
        "startup_sweep",
        "image_present",
        "start_instance_container",
        "install_sigterm_handler",
        "copy_in",
        "remove",
        "restore",
    ]


def test_slow_pull_charges_setup_and_the_loop_against_one_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the loop's deadline drifting past entry + limit -
    # reserve after a slow pull (a 600 s pull pushed the first
    # generate() to entry + 1485 s), and the saved elapsed time
    # excluding the setup. One deadline from entry: the pull is
    # charged against it, the loop receives only the remaining time,
    # and the saved total includes the setup.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    clock = _ScriptedClock()
    fake = FakeDocker(
        output,
        image_present=False,
        clock=clock,
        advance={"pull_image": 600.0},
    )
    evidence = _wire_real_loop(
        monkeypatch,
        output,
        [_llm_response("```python\nprint('x')\n```")],
        [_ExecResult("final", final_answer="42")],
        clock,
    )
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is True
    assert sol.solution == "42"
    # The loop worked with entry + limit - reserve (885 s), never
    # loop-start + limit - reserve (1485 s).
    assert evidence["llm"].deadlines == [885.0]
    # The pull ran under the cap, charged to the same deadline.
    assert ("pull_image", SWE_TASK["docker_image"], 600) in fake.calls
    # The saved elapsed time includes the 600 s of setup.
    assert sol.total_time_seconds == 601.0


def test_exhausted_budget_before_the_first_model_call_writes_an_honest_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a pull that ate the budget still starting the loop and
    # paying for a model call. When the remaining time cannot fund one
    # step, the model is never called: an honest FAILED record with
    # zero requests and zero iterations, the error naming the seconds
    # left, exit 0.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    clock = _ScriptedClock()
    fake = FakeDocker(
        output,
        image_present=False,
        clock=clock,
        advance={"pull_image": 890.0},
    )
    evidence = _wire_real_loop(
        monkeypatch,
        output,
        [_llm_response("```python\nprint('x')\n```")],
        [_ExecResult("ok")],
        clock,
    )
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None
    assert sol.error.startswith("Task deadline exceeded")
    assert "10.0" in sol.error
    assert sol.total_requests == 0
    assert sol.iterations == 0
    # The model was never called, and no rescue ran either.
    assert evidence["llm"].deadlines == []
    assert evidence["tool_calls"] == []


def test_pull_timeout_is_bounded_by_the_remaining_task_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the pull timeout ignoring the already-consumed budget —
    # it must be min(600, remaining - reserve) and stay positive.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    clock = _ScriptedClock()
    fake = FakeDocker(
        output,
        image_present=False,
        clock=clock,
        advance={"image_present": 750.0},
    )
    _wire_happy_stack(monkeypatch, output, None)
    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    # remaining = 150 s -> timeout = min(600, 150 - 15) = 135 s.
    assert fake.calls[2] == ("pull_image", SWE_TASK["docker_image"], 135)


def test_no_pull_when_only_the_reserve_remains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a pull started when the remaining time cannot cover it
    # plus the reserve — no pull runs at all and the honest failure
    # names the seconds left.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    clock = _ScriptedClock()
    fake = FakeDocker(
        output,
        image_present=False,
        clock=clock,
        advance={"image_present": 890.0},
    )
    _wire_happy_stack(monkeypatch, output, None)
    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None
    assert sol.error.startswith("Task deadline exceeded")
    assert "10.0" in sol.error
    assert fake.names() == ["startup_sweep", "image_present"]


def test_rescue_skipped_when_only_the_reserve_remains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: get_patch called when only the reserve remains — the
    # rescue is skipped with its suffix, the budget reason stays
    # first, and no tool call is made.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    clock = _ScriptedClock()
    evidence = _wire_happy_stack(
        monkeypatch,
        output,
        _loop_budget_result("Budget exhausted: input tokens"),
        _text_result(PATCH),
        clock=clock,
        advance=890.0,
    )
    monkeypatch.setattr(time, "monotonic", clock)
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == ""
    assert sol.error == (
        "Budget exhausted: input tokens"
        "; patch rescue skipped: task deadline reached"
    )
    assert evidence["tool_calls"] == []
    assert evidence["tool_timeouts"] == []


@pytest.mark.parametrize(
    ("advance", "expected_timeout"),
    [(800.0, 5.0), (884.0, 1.0)],
    ids=["cap-bounded", "remaining-bounded"],
)
def test_rescue_timeout_is_bounded_by_the_remaining_task_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    advance: float,
    expected_timeout: float,
) -> None:
    # Catches: get_patch called without a bounded timeout — the rescue
    # gets min(5, remaining - reserve) seconds, still bounded when the
    # remaining time itself is below the cap.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _local_testbed(tmp_path, monkeypatch)
    clock = _ScriptedClock()
    evidence = _wire_happy_stack(
        monkeypatch,
        output,
        _loop_budget_result("Budget exhausted: input tokens"),
        _text_result(PATCH),
        clock=clock,
        advance=advance,
    )
    monkeypatch.setattr(time, "monotonic", clock)
    code = agent_swebench.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.solution == PATCH
    assert sol.error == (
        "Budget exhausted: input tokens"
        "; partial patch captured from the testbed after the budget"
        " ran out"
    )
    assert evidence["tool_timeouts"] == [expected_timeout]


@pytest.mark.parametrize(
    "interrupt",
    [KeyboardInterrupt(), SystemExit()],
    ids=["keyboard-interrupt", "system-exit"],
)
def test_interrupted_rescue_keeps_the_loop_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt: BaseException,
) -> None:
    # Catches: an interrupt during the optional patch rescue
    # discarding the loop's completed work — the saved record keeps
    # the loop's request, step and budget reason and only gains the
    # interruption suffix; the teardown still runs after the save and
    # the interrupt is re-raised afterwards.
    task = SWEBenchTaskInput.model_validate(SWE_TASK)
    output = tmp_path / "solution.json"
    clock = _ScriptedClock()
    fake = FakeDocker(output)
    evidence = _wire_real_loop(
        monkeypatch,
        output,
        [_llm_response("```python\nprint('x')\n```")],
        [_ExecResult("ok")],
        clock,
        tool_result=interrupt,
    )
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    limits: dict[str, object] = dict(_models_payload()["limits"]["swebench"])
    limits["max_iterations"] = 1
    with pytest.raises(type(interrupt)):
        agent_swebench.run_task(
            task=task,
            llm=evidence["llm"],
            cfg=load_config(None),
            limits=limits,
            model=MODEL_NAME,
            output=output,
            docker=True,
        )
    sol = _load(output)
    assert sol.success is False
    assert sol.total_requests == 1
    assert sol.iterations == 1
    assert sol.error == (
        "Budget exhausted: iteration limit reached"
        "; interrupted during patch rescue"
    )
    # The teardown ran, and it ran after the save.
    assert fake.artifact_at_remove is True
    assert ("remove", fake.container) in fake.calls
    assert ("restore",) in fake.calls
    assert evidence["calls"] == ["shutdown", "close"]


def test_container_is_removed_even_when_the_connection_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a failed MCP connect leaking the container — the eval
    # script was already copied through the started container, so the
    # teardown must still remove that same object (and restore the
    # sigterm handler) after the artifact is saved.
    class DyingManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            raise RuntimeError("connect boom")

        def close(self) -> None:
            pass

    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    fake = FakeDocker(output)
    _wire_happy_stack(monkeypatch, output, None)
    monkeypatch.setattr(agent_swebench, "MCPClientManager", DyingManager)
    monkeypatch.setattr(agent_swebench, "container_runtime", lambda: fake)
    code = agent_swebench.main(
        _argv(tmp_path, output, models_file, "--docker")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error == "connect boom"
    # The same object that was started and copied into is removed,
    # and the previous SIGTERM handler is restored, after the save.
    assert ("copy_in", fake.container, fake.calls[4][2], "/eval.sh") == (
        fake.calls[4]
    )
    assert ("remove", fake.container) in fake.calls
    assert ("restore",) in fake.calls
    assert fake.artifact_at_remove is True
