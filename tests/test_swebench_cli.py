"""Tests for the SWE-bench CLI (T24): the local (--no-docker) path.

Every server, manager, sandbox, loop and LLM is a fake — no Docker,
no network, no model call. The fake patterns follow
tests/test_mbpp_cli.py.
"""

import json
import os
import shlex
import sys
from pathlib import Path

import pytest
from mcp.types import CallToolResult, TextContent

import agent_swebench
from mcp_client.manager import MCPClientError
from models import SolutionOutput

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
) -> type:
    """An MCPClientManager double: no session; records the env the
    server would have seen at connect, plus the bytes of the file
    named by EVAL_SCRIPT_PATH at that moment. call_tool records its
    (name, arguments) and returns the canned tool_result — or raises
    it when it is an exception. close() records whether the artifact
    was already on disk — the save must precede the teardown.
    """

    class RecordingManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            env_at_connect["command"] = command
            for key in ENV_KEYS:
                env_at_connect[key] = os.environ.get(key)
            script = env_at_connect["EVAL_SCRIPT_PATH"]
            if script is not None:
                env_at_connect["eval_bytes"] = Path(str(script)).read_bytes()

        def list_tools(self) -> list[object]:
            return []

        def list_resources(self) -> list[object]:
            return []

        def list_prompts(self) -> list[object]:
            return []

        def call_tool(self, name: str, arguments: object) -> object:
            tool_calls.append((name, arguments))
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
) -> type:
    """An AgentLoop double: records init/run args. None means a
    successful run whose SolutionOutput is built from the run args, so
    the test can prove what the CLI fed the loop reached the saved
    artifact; an exception is raised; a SolutionOutput is returned
    verbatim (the rescue tests feed it budget-stop results).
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
        ) -> None:
            loop_init.append(final_validator)

        def run(
            self, task_prompt: str, benchmark: str, task_id: object
        ) -> SolutionOutput:
            loop_run.append((benchmark, task_id))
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
) -> dict[str, object]:
    """Install the LLM, manager, sandbox and loop fakes; return the
    recorded evidence: the connect-env, the teardown call order, the
    per-call artifact-on-disk flag, the loop's init/run args, and the
    manager's tool calls."""
    calls: list[str] = []
    saved: list[bool] = []
    env_at_connect: dict[str, object] = {}
    loop_init: list[object] = []
    loop_run: list[tuple[str, object]] = []
    tool_calls: list[object] = []
    monkeypatch.setattr(agent_swebench, "LLMClient", _llm_class([]))
    monkeypatch.setattr(
        agent_swebench,
        "MCPClientManager",
        _manager_class(
            calls, saved, env_at_connect, output, tool_calls, tool_result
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
        _loop_class(outcome, loop_init, loop_run),
    )
    return {
        "calls": calls,
        "saved": saved,
        "env": env_at_connect,
        "loop_init": loop_init,
        "loop_run": loop_run,
        "tool_calls": tool_calls,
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
