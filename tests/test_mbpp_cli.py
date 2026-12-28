"""Tests for the MBPP CLI (T19): the plain task prompt and the
end-to-end wiring — argparse, input validation, the REAL mbpp-tools
MCP server over stdio, the REAL sandbox, and the final validator.
"""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import agent.final_check
import agent_mbpp
from agent.final_check import FinalCheckLog
from agent.prompts import SWEBENCH_HEAD, build_system_prompt
from agent.task_prompt import (
    build_mbpp_task_prompt,
    build_swebench_task_prompt,
)
from llm.client import LLMResponse
from mcp_client.manager import MCPClientError
from models import MBPPTaskInput, SolutionOutput, SWEBenchTaskInput
from sandbox.config import load_config
from sandbox.process import ExecutionResult, SandboxError, SandboxProcess

API_URL = "https://example.test/v1"
MODEL_NAME = "gemini-3.5-flash"

TASK = {
    "task_id": 11,
    "task_definition": (
        "Write a function add that returns the sum of two numbers."
    ),
    "function_definition": "def add(a, b):",
    "test_imports": [],
    "test_list": ["assert add(1, 2) == 3", "assert add(2, 3) == 5"],
}
TESTS = TASK["test_list"]

SWE_TASK = {
    "instance_id": "sympy__sympy-23534",
    "problem_statement": "The derivative is wrong for x = 0.",
    "docker_image": (
        "swebench/sweb.eval.x86_64.sympy_1776_sympy-23534:latest"
    ),
    "eval_script": "echo run-tests",
}


def _response(text: str) -> LLMResponse:
    """One scripted completion (same shape as tests/test_loop.py)."""
    return LLMResponse(
        text=text,
        input_tokens=100,
        output_tokens=20,
        request_time_ms=5.0,
        retries=0,
        api_url=API_URL,
        model_name=MODEL_NAME,
        finish_reason="stop",
        usage_raw={},
    )


def _reply(code: str) -> LLMResponse:
    """A completion whose text carries one python code block."""
    return _response("Thought: acting.\n```python\n" + code + "\n```")


def _happy_replies() -> list[LLMResponse]:
    """Step 1 defines the function and tests it; step 2 submits it."""
    define = (
        "Thought: define the function and run the public tests.\n"
        "```python\n"
        'code = """\ndef add(a, b):\n    return a + b\n"""\n'
        "print(run_tests(code, " + json.dumps(TESTS) + "))\n"
        "```"
    )
    submit = (
        "Thought: the visible tests passed; submit the code.\n"
        "```python\nfinal_answer(code)\n```"
    )
    return [_response(define), _response(submit)]


def _llm_class(
    replies: list[LLMResponse],
    init_log: list[dict[str, object]],
) -> type:
    """An LLMClient double class: records init args, replays replies."""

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
            self._replies = iter(replies)

        def generate(
            self,
            messages: object,
            model: str,
            stop: object = None,
            max_tokens: object = None,
            *,
            deadline: object = None,
        ) -> LLMResponse:
            return next(self._replies)

    return ScriptedLLM


def _write_task(tmp_path: Path) -> Path:
    path = tmp_path / "mbpp_11.json"
    path.write_text(json.dumps(TASK), encoding="utf-8")
    return path


def _models_payload(**limit_overrides: object) -> dict[str, object]:
    """A valid models config dict, with limits.mbpp overridden."""
    mbpp: dict[str, object] = {
        "max_iterations": 5,
        "max_input_tokens": 6000,
        "max_output_tokens": 1500,
        "max_time_seconds": 120.0,
    }
    mbpp.update(limit_overrides)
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
        "limits": {"mbpp": mbpp},
    }


def _write_models(tmp_path: Path, **limit_overrides: object) -> Path:
    data = _models_payload(**limit_overrides)
    path = tmp_path / "models.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _argv(
    tmp_path: Path,
    output: Path,
    models_file: Path | None,
    *extra: str,
) -> list[str]:
    args = [
        "--task-file",
        str(tmp_path / "mbpp_11.json"),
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


def test_task_prompt_is_plain() -> None:
    # Catches: examples, hints or hidden-test text leaking into the
    # task prompt — it must carry the task's own text and nothing else.
    task = MBPPTaskInput(
        task_id=11,
        task_definition=TASK["task_definition"],
        function_definition=TASK["function_definition"],
        test_imports=["import math"],
        test_list=list(TESTS),
    )
    prompt = build_mbpp_task_prompt(task)
    assert task.task_definition in prompt
    assert task.function_definition in prompt
    for test in task.test_list:
        assert test in prompt
    for import_line in task.test_imports:
        assert import_line in prompt
    assert "final_answer(code)" in prompt
    # Nothing else: removing the four labels, the task's own text and
    # the closing line leaves only whitespace behind.
    remainder = prompt
    for known in (
        "Task definition:",
        "Function signature:",
        "Public tests:",
        "Imports:",
        task.task_definition,
        task.function_definition,
        *task.test_list,
        *task.test_imports,
        (
            "When the public tests pass, submit the function code with "
            "final_answer(code)."
        ),
    ):
        remainder = remainder.replace(known, "")
    assert remainder.strip() == ""


def test_swebench_prompt_carries_instance_repo_statement_and_hints() -> None:
    # Catches: a section dropped from the SWE-bench task prompt — the
    # instance, the repo, the problem statement and the hints must all
    # appear, with nothing else: the head (SWEBENCH_HEAD) belongs to
    # the system prompt, never to the task prompt itself.
    task = SWEBenchTaskInput(
        instance_id="sympy__sympy-23534",
        problem_statement="The derivative is wrong for x = 0.",
        docker_image=(
            "swebench/sweb.eval.x86_64.sympy_1776_sympy-23534:latest"
        ),
        eval_script="echo run-tests",
        hints_text="Check the value at zero.",
        repo="sympy/sympy",
    )
    prompt = build_swebench_task_prompt(task)
    assert task.instance_id in prompt
    assert task.repo in prompt
    assert task.problem_statement in prompt
    assert task.hints_text in prompt
    # The head is SWEBENCH_HEAD: the loop composes it with the manual
    # when the benchmark is "swebench"; the task prompt adds none.
    assert SWEBENCH_HEAD not in prompt
    assert build_system_prompt("", "swebench") == SWEBENCH_HEAD
    remainder = prompt
    for known in (
        "Instance:",
        "Repository:",
        "Problem statement:",
        "Hints:",
        task.instance_id,
        task.repo,
        task.problem_statement,
        task.hints_text,
    ):
        remainder = remainder.replace(known, "")
    assert remainder.strip() == ""


def test_swebench_prompt_with_empty_hints_has_no_hints_section() -> None:
    # Catches: an empty hints_text rendered as a labelled nothing.
    task = SWEBenchTaskInput(
        instance_id="sympy__sympy-23534",
        problem_statement="The derivative is wrong for x = 0.",
        docker_image=(
            "swebench/sweb.eval.x86_64.sympy_1776_sympy-23534:latest"
        ),
        eval_script="echo run-tests",
        hints_text="",
        repo="sympy/sympy",
    )
    prompt = build_swebench_task_prompt(task)
    assert "Hints:" not in prompt
    assert prompt.endswith(task.problem_statement)


def test_end_to_end_solution_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: broken CLI wiring — the saved artifact must be a valid
    # SolutionOutput of a successful, fully traced run.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    monkeypatch.setattr(
        agent_mbpp, "LLMClient", _llm_class(_happy_replies(), [])
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.benchmark == "mbpp"
    assert sol.task_id == "11"
    assert sol.success is True
    assert len(sol.steps) >= 2
    for step in sol.steps:
        assert step.api_url == API_URL
        assert step.model_name == MODEL_NAME


def test_budget_exhaustion_saves_a_failed_solution_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a failed run lost or a non-zero exit on a handled outcome.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    monkeypatch.setattr(
        agent_mbpp,
        "LLMClient",
        _llm_class([_reply("print(1)")], []),  # never submits
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "Budget exhausted" in sol.error


def test_mcp_start_failure_saves_a_failed_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a connect failure crashing the CLI, exiting non-zero, or
    # leaving an orphan sandbox worker behind.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    missing = tmp_path / "no_such_server.py"
    monkeypatch.setattr(
        agent_mbpp,
        "server_command",
        lambda: f"{sys.executable} {missing}",
    )
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "cannot connect" in sol.error
    listing = subprocess.run(
        ["ps", "-eo", "args"],
        capture_output=True,
        text=True,
        check=False,
    )
    # A failed ps must fail the test, not read as "no worker".
    assert listing.returncode == 0
    assert "sandbox.worker" not in listing.stdout, (
        "a sandbox worker survived a failed MCP start"
    )


def test_teardown_failure_preserves_the_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a raising close() crashing the CLI or overwriting the
    # recorded error in the saved artifact.

    class RaisingCloseManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            pass  # pretend the session opened

        def list_tools(self) -> list[object]:
            raise MCPClientError("discovery failed: no session")

        def list_resources(self) -> list[object]:
            return []

        def list_prompts(self) -> list[object]:
            return []

        def close(self) -> None:
            # The save happens BEFORE teardown: at the moment close()
            # starts, the artifact must already be on disk.
            teardown_seen["artifact_saved"] = output.exists()
            raise RuntimeError("close exploded")

    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    teardown_seen: dict[str, bool] = {}
    monkeypatch.setattr(agent_mbpp, "MCPClientManager", RaisingCloseManager)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    # Order check: close() recorded whether the artifact was already
    # on disk when teardown began (the save precedes the teardown).
    assert teardown_seen["artifact_saved"] is True
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None
    assert "discovery failed" in sol.error
    assert "close exploded" not in sol.error


def test_shutdown_failure_preserves_the_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a failing sandbox shutdown crashing the CLI, being read
    # as a task error, or masking the saved artifact.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    monkeypatch.setattr(
        agent_mbpp,
        "LLMClient",
        _llm_class([_reply("print(1)")], []),  # never submits
    )

    class RaisingShutdown(SandboxProcess):
        def shutdown(self) -> None:
            super().shutdown()
            raise RuntimeError("shutdown exploded")

    monkeypatch.setattr(agent_mbpp, "SandboxProcess", RaisingShutdown)
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "Budget exhausted" in sol.error
    assert "shutdown exploded" not in sol.error


def test_unwritable_output_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a failed save reported but treated as a handled outcome.
    # The artifact write IS the delivery: exit 1, after the teardown.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    close_calls: list[bool] = []

    class RecordingManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            raise MCPClientError(f"cannot connect to {command}")

        def close(self) -> None:
            close_calls.append(True)

    missing = tmp_path / "no_such_server.py"
    monkeypatch.setattr(
        agent_mbpp,
        "server_command",
        lambda: f"{sys.executable} {missing}",
    )
    monkeypatch.setattr(agent_mbpp, "MCPClientManager", RecordingManager)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))

    def broken_save(sol: SolutionOutput, path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(agent_mbpp, "save_solution", broken_save)
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 1
    captured = capsys.readouterr()
    assert str(output) in captured.err
    assert "disk full" in captured.err
    assert close_calls == [True]  # teardown ran before the re-raise
    assert not output.exists()


def test_missing_task_file_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unreadable task file reaching the run, or a server
    # spawned before the inputs were validated.
    monkeypatch.setattr(
        agent_mbpp,
        "server_command",
        lambda: (_ for _ in ()).throw(
            AssertionError("server started before inputs were validated")
        ),
    )
    output = tmp_path / "solution.json"
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            None,
            "--task-file",
            str(tmp_path / "missing.json"),
        )
    )
    assert code == 1
    assert not output.exists()


def test_impossible_limits_exit_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: limits the Budget rejects (agent/limits.py) spawning a
    # server before the config is refused — exit 1, no server at all.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_time_seconds=1)
    output = tmp_path / "solution.json"
    server_calls: list[str] = []

    def tripwire() -> str:
        server_calls.append("called")
        return f"{sys.executable} {tmp_path / 'missing.py'}"

    monkeypatch.setattr(agent_mbpp, "server_command", tripwire)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 1
    captured = capsys.readouterr()
    assert "limits" in captured.err
    assert server_calls == []


def test_bad_arguments_exit_two() -> None:
    # Catches: usage errors swallowed as handled outcomes.
    with pytest.raises(SystemExit) as excinfo:
        agent_mbpp.main([])
    assert excinfo.value.code == 2


def test_max_iterations_flag_overrides_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the flag ignored — the config alone allows five steps.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    replies = [_reply("print(1)"), _reply("print(2)"), _reply("print(3)")]
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class(replies, []))
    code = agent_mbpp.main(
        _argv(tmp_path, output, models_file, "--max-iterations", "1")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.iterations == 1
    assert sol.error is not None and "Budget exhausted" in sol.error


def test_provider_url_reaches_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the override dropped between the flag and the client.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    init_log: list[dict[str, object]] = []
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], init_log))
    missing = tmp_path / "no_such_server.py"
    monkeypatch.setattr(
        agent_mbpp,
        "server_command",
        lambda: f"{sys.executable} {missing}",
    )
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            models_file,
            "--provider-url",
            "https://example.test/v1",
        )
    )
    assert code == 0
    assert init_log == [
        {"provider_url": "https://example.test/v1", "provider": None}
    ]
    # Without the flags the client gets None: each provider keeps its
    # own api_url from the config.
    init_log.clear()
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    assert init_log == [{"provider_url": None, "provider": None}]


def test_provider_flag_without_url_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: --provider accepted without --provider-url — without an
    # endpoint override there is nothing to bind, so it is refused as
    # an input error before any server starts.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(
        _argv(tmp_path, output, models_file, "--provider", "google")
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "--provider" in captured.err
    assert not output.exists()


def test_provider_and_url_flags_reach_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the --provider flag dropped between argparse and the
    # client constructor.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    init_log: list[dict[str, object]] = []
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], init_log))
    missing = tmp_path / "no_such_server.py"
    monkeypatch.setattr(
        agent_mbpp,
        "server_command",
        lambda: f"{sys.executable} {missing}",
    )
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            models_file,
            "--provider-url",
            "https://proxy.example/v1",
            "--provider",
            "google",
        )
    )
    assert code == 0
    assert init_log == [
        {"provider_url": "https://proxy.example/v1", "provider": "google"}
    ]


def _no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tripwire: server_command() must never run for an input error."""
    monkeypatch.setattr(
        agent_mbpp,
        "server_command",
        lambda: (_ for _ in ()).throw(
            AssertionError("server started before inputs were validated")
        ),
    )


def test_swebench_task_file_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a SWE-bench dump accepted by the MBPP CLI — the
    # instance_id dispatch is refused before any server starts.
    swe_path = tmp_path / "swe_task.json"
    swe_path.write_text(json.dumps(SWE_TASK), encoding="utf-8")
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(
        _argv(tmp_path, output, models_file, "--task-file", str(swe_path))
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "not an MBPP task" in captured.err
    assert not output.exists()


def test_unknown_model_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a name outside the config's models reaching the client
    # or the run — refused before any server starts.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(
        _argv(tmp_path, output, models_file, "--model-name", "no-such-model")
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "unknown model 'no-such-model'" in captured.err
    assert not output.exists()


@pytest.mark.parametrize(
    ("payload", "why"),
    [
        ([], "models config must be a JSON object"),
        (
            {"models": [], "providers": [], "limits": {}},
            "limits.mbpp must be present",
        ),
        (
            {
                "models": [{"canonical": MODEL_NAME, "providers": {}}],
                "providers": [],
                "limits": {
                    "mbpp": {
                        "max_iterations": "five",
                        "max_input_tokens": 6000,
                        "max_output_tokens": 1500,
                        "max_time_seconds": 120.0,
                    }
                },
            },
            "limits.mbpp.max_iterations must be a number",
        ),
    ],
    ids=["not-an-object", "missing-limits-mbpp", "non-numeric-limit"],
)
def test_invalid_models_config_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    payload: object,
    why: str,
) -> None:
    # Catches: a malformed models config reaching the run — each shape
    # is refused before any server starts.
    _write_task(tmp_path)
    bad = tmp_path / "models_bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(_argv(tmp_path, output, bad))
    assert code == 1, why
    captured = capsys.readouterr()
    assert "models config" in captured.err
    assert not output.exists()


@pytest.mark.parametrize(
    ("payload", "needle"),
    [
        (_models_payload(max_iterations=1.5), "max_iterations"),
        (_models_payload(max_time_seconds=float("nan")), "max_time_seconds"),
        (
            {
                **_models_payload(),
                "models": [{"canonical": [MODEL_NAME], "providers": {}}],
            },
            "canonical",
        ),
    ],
    ids=["float-iterations", "nan-time-limit", "list-canonical"],
)
def test_malformed_config_values_exit_one_before_any_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    payload: object,
    needle: str,
) -> None:
    # Catches: a limit or model field of the wrong type or value
    # reaching the Budget or the client — refused before any server
    # starts, one clear message naming the file and the field.
    _write_task(tmp_path)
    bad = tmp_path / "models_bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(_argv(tmp_path, output, bad))
    assert code == 1
    captured = capsys.readouterr()
    assert "models config" in captured.err
    assert needle in captured.err
    assert not output.exists()


def test_invalid_sandbox_config_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a sandbox config that cannot be loaded reaching the run
    # — a missing file and invalid JSON are both refused before any
    # server starts.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    missing = tmp_path / "missing_sandbox.json"
    bad_json = tmp_path / "sandbox_bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    for broken in (missing, bad_json):
        code = agent_mbpp.main(
            _argv(
                tmp_path,
                output,
                models_file,
                "--sandbox-config",
                str(broken),
            )
        )
        assert code == 1, f"{broken} should exit 1"
        captured = capsys.readouterr()
        assert "cannot load the sandbox config" in captured.err
        assert not output.exists()


def test_sandbox_config_flag_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the --sandbox-config flag dropped between argparse and
    # the sandbox — the built SandboxProcess must carry exactly the
    # file's settings. The fast MCP path (a stub manager, an LLM with
    # no replies) keeps this off the real server.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    sandbox_file = tmp_path / "sandbox.json"
    sandbox_file.write_text(
        json.dumps({"max_memory_mb": 256}), encoding="utf-8"
    )
    built: list[object] = []

    class RecordingSandbox:
        def __init__(
            self, cfg: object, tools: object, dispatcher: object
        ) -> None:
            built.append(cfg)

        def shutdown(self) -> None:
            pass

    class FastManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            pass  # pretend the session opened

        def list_tools(self) -> list[object]:
            return []

        def list_resources(self) -> list[object]:
            return []

        def list_prompts(self) -> list[object]:
            return []

        def close(self) -> None:
            pass

    monkeypatch.setattr(agent_mbpp, "MCPClientManager", FastManager)
    monkeypatch.setattr(agent_mbpp, "SandboxProcess", RecordingSandbox)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            models_file,
            "--sandbox-config",
            str(sandbox_file),
        )
    )
    assert code == 0
    assert built == [load_config(sandbox_file)]


def test_server_command_quotes_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: an unquoted command line — a repository path with a
    # space breaks the manager's shlex split (mcp_client/manager.py),
    # so both parts must be shlex-quoted.
    spaced_dir = tmp_path / "re po dir"
    monkeypatch.setattr(
        agent_mbpp, "__file__", str(spaced_dir / "agent_mbpp.py")
    )
    assert shlex.split(agent_mbpp.server_command()) == [
        sys.executable,
        str(spaced_dir.resolve() / "mcp_tools_mbpp.py"),
    ]


def test_empty_provider_url_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: an explicitly empty --provider-url passing the
    # `is not None` check and blanking every endpoint — refused as an
    # input error, one agent_mbpp: line, before any server starts.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"
    _no_server(monkeypatch)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    for blank in ("", "   "):
        code = agent_mbpp.main(
            _argv(tmp_path, output, models_file, "--provider-url", blank)
        )
        assert code == 1, repr(blank)
        captured = capsys.readouterr()
        lines = captured.err.strip().splitlines()
        assert len(lines) == 1, (repr(blank), captured.err)
        assert lines[0].startswith("agent_mbpp:"), captured.err
        assert not output.exists()


def test_interrupt_during_save_exits_one_naming_the_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: an exception whose str() is empty (e.g. a
    # KeyboardInterrupt during the save) reported as
    # "cannot save <path>: " with no reason — the message must name
    # the exception type.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path)
    output = tmp_path / "solution.json"

    class FastManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            pass  # pretend the session opened

        def list_tools(self) -> list[object]:
            raise MCPClientError("discovery failed: no session")

        def close(self) -> None:
            pass

    def interrupted_save(sol: SolutionOutput, path: Path) -> None:
        raise KeyboardInterrupt()

    monkeypatch.setattr(agent_mbpp, "MCPClientManager", FastManager)
    monkeypatch.setattr(agent_mbpp, "LLMClient", _llm_class([], []))
    monkeypatch.setattr(agent_mbpp, "save_solution", interrupted_save)
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 1
    captured = capsys.readouterr()
    assert "cannot save" in captured.err
    assert "KeyboardInterrupt" in captured.err
    assert not output.exists()


_FINAL_ANSWER = "def f(): return 1"


def _submit_reply() -> LLMResponse:
    """One completion that submits the constant final answer."""
    return _response(
        "Thought: submit.\n```python\n"
        "final_answer('" + _FINAL_ANSWER + "')\n```"
    )


def _fast_manager() -> type:
    """A manager double: connects instantly, discovers no tools."""

    class FastManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect_stdio(self, command: str) -> None:
            pass  # pretend the session opened

        def list_tools(self) -> list[object]:
            return []

        def list_resources(self) -> list[object]:
            return []

        def list_prompts(self) -> list[object]:
            return []

        def close(self) -> None:
            pass

    return FastManager


def _light_sandbox(dispatchers: list[object]) -> type:
    """A sandbox double: nothing spawned; a final_answer call ends the
    step with the constant answer, anything else is an ok step. Every
    instance records the dispatcher it was built with."""

    class LightSandbox:
        def __init__(
            self, cfg: object, tools: object, dispatcher: object
        ) -> None:
            dispatchers.append(dispatcher)

        def execute(
            self, code: str, *, task_deadline: float
        ) -> ExecutionResult:
            if "final_answer(" in code:
                return ExecutionResult("final", "", None, _FINAL_ANSWER)
            return ExecutionResult("ok", "")

        def shutdown(self) -> None:
            pass

    return LightSandbox


def test_default_arm_is_the_sandbox_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a changed default arm, or the MCP builder running
    # without --final-check mcp.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    sandbox_calls: list[tuple[object, ...]] = []
    mcp_calls: list[tuple[object, ...]] = []

    def recording_sandbox(*args: object, **kwargs: object) -> object:
        sandbox_calls.append(args)
        return lambda answer: True

    def recording_mcp(*args: object, **kwargs: object) -> object:
        mcp_calls.append(args)
        return lambda answer: True

    monkeypatch.setattr(agent_mbpp, "build_final_validator", recording_sandbox)
    monkeypatch.setattr(agent_mbpp, "build_mcp_final_validator", recording_mcp)
    monkeypatch.setattr(agent_mbpp, "MCPClientManager", _fast_manager())
    monkeypatch.setattr(agent_mbpp, "SandboxProcess", _light_sandbox([]))
    monkeypatch.setattr(
        agent_mbpp, "LLMClient", _llm_class([_reply("print(1)")], [])
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    assert len(sandbox_calls) == 1
    assert mcp_calls == []


def test_mcp_arm_uses_the_runs_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the MCP arm building its own dispatcher, dropping the
    # task's public tests, or losing the run's shared log.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    sandbox_dispatchers: list[object] = []
    sandbox_calls: list[tuple[object, ...]] = []
    mcp_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def recording_sandbox(*args: object, **kwargs: object) -> object:
        sandbox_calls.append(args)
        return lambda answer: True

    def recording_mcp(*args: object, **kwargs: object) -> object:
        mcp_calls.append((args, kwargs))
        return lambda answer: True

    monkeypatch.setattr(agent_mbpp, "build_final_validator", recording_sandbox)
    monkeypatch.setattr(agent_mbpp, "build_mcp_final_validator", recording_mcp)
    monkeypatch.setattr(agent_mbpp, "MCPClientManager", _fast_manager())
    monkeypatch.setattr(
        agent_mbpp, "SandboxProcess", _light_sandbox(sandbox_dispatchers)
    )
    monkeypatch.setattr(
        agent_mbpp, "LLMClient", _llm_class([_reply("print(1)")], [])
    )
    code = agent_mbpp.main(
        _argv(tmp_path, output, models_file, "--final-check", "mcp")
    )
    assert code == 0
    assert len(mcp_calls) == 1
    args, kwargs = mcp_calls[0]
    dispatcher, test_imports, test_list = args[0], args[1], args[2]
    assert dispatcher is sandbox_dispatchers[0]
    assert test_imports == TASK["test_imports"]
    assert test_list == TESTS
    assert isinstance(kwargs["log"], FinalCheckLog)
    assert sandbox_calls == []


def test_final_check_log_is_written_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a sidecar written without the flag, a wrong arm label,
    # or counters that do not match the run (a vetoed sandbox check,
    # and an MCP check that could not run — which must not fake an
    # acceptance but end the run through the budget).
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"

    class VetoSandbox(SandboxProcess):
        def execute(
            self, code: str, *, task_deadline: float
        ) -> ExecutionResult:
            return ExecutionResult(
                "error",
                "",
                error="AssertionError",
                final_answer=None,
            )

    monkeypatch.setattr(agent_mbpp, "MCPClientManager", _fast_manager())
    monkeypatch.setattr(agent_mbpp, "SandboxProcess", _light_sandbox([]))
    monkeypatch.setattr(agent.final_check, "SandboxProcess", VetoSandbox)
    monkeypatch.setattr(
        agent_mbpp, "LLMClient", _llm_class([_submit_reply()], [])
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    assert output.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "mbpp_11.json",
        "models.json",
        "solution.json",
    ]

    log_path = tmp_path / "final_check_sandbox.json"
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            models_file,
            "--final-check-log",
            str(log_path),
        )
    )
    assert code == 0
    assert _load(output).success is False  # the veto stands
    data = json.loads(log_path.read_text(encoding="utf-8"))
    durations = data.pop("durations_ms")
    assert data == {
        "arm": "sandbox",
        "checks": 1,
        "rejections": 1,
        "infra_failures": 0,
        "rejected": [{"check": 1, "answer": _FINAL_ANSWER}],
    }
    assert len(durations) == 1

    log_path = tmp_path / "final_check_mcp.json"
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            models_file,
            "--final-check",
            "mcp",
            "--final-check-log",
            str(log_path),
        )
    )
    assert code == 0
    # The unrun check is not a verdict: the answer stays unaccepted,
    # the run ends through the budget, and the observation names the
    # cause.
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "Budget exhausted" in sol.error
    assert "could not run" in sol.steps[0].sandbox_output
    assert "unknown tool: run_tests" in sol.steps[0].sandbox_output
    data = json.loads(log_path.read_text(encoding="utf-8"))
    durations = data.pop("durations_ms")
    assert data == {
        "arm": "mcp",
        "checks": 1,
        "rejections": 0,
        "infra_failures": 1,
        "rejected": [],
    }
    assert len(durations) == 1


def test_mcp_arm_healthy_validator_accepts_a_correct_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Control: with a healthy run_tests verdict, the MCP arm accepts a
    # correct submission end to end.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    monkeypatch.setattr(agent_mbpp, "MCPClientManager", _fast_manager())
    monkeypatch.setattr(agent_mbpp, "SandboxProcess", _light_sandbox([]))
    monkeypatch.setattr(
        agent_mbpp,
        "build_mcp_final_validator",
        lambda *args, **kwargs: lambda answer: True,
    )
    monkeypatch.setattr(
        agent_mbpp, "LLMClient", _llm_class([_submit_reply()], [])
    )
    code = agent_mbpp.main(
        _argv(tmp_path, output, models_file, "--final-check", "mcp")
    )
    assert code == 0
    sol = _load(output)
    assert sol.success is True
    assert _FINAL_ANSWER in sol.solution


def test_unwritable_final_check_log_exits_1_after_the_solution_is_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a sidecar failure swallowed as a handled outcome, or
    # the solution lost when the sidecar cannot be written.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    blocker = tmp_path / "blocker"
    blocker.write_text("a regular file", encoding="utf-8")
    log_path = blocker / "final_check.json"
    monkeypatch.setattr(agent_mbpp, "MCPClientManager", _fast_manager())
    monkeypatch.setattr(agent_mbpp, "SandboxProcess", _light_sandbox([]))
    monkeypatch.setattr(
        agent_mbpp, "LLMClient", _llm_class([_reply("print(1)")], [])
    )
    code = agent_mbpp.main(
        _argv(
            tmp_path,
            output,
            models_file,
            "--final-check-log",
            str(log_path),
        )
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "cannot save" in captured.err
    assert output.exists()
    assert not log_path.exists()


def _submit(code: str) -> LLMResponse:
    """One iteration: define the function and submit it directly."""
    block = "code = " + json.dumps(code) + "\nfinal_answer(code)"
    return _reply(block)


def test_unverifiable_submission_is_never_marked_successful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the T19 review regression — a validation worker that
    # cannot start saved a WRONG answer with success=true. The check
    # must refuse to fake a verdict: the run ends in the budget stop,
    # the artifact stays failed, and the observation names the cause.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"

    class BrokenStart(SandboxProcess):
        def start(self) -> None:
            raise SandboxError("worker did not start")

    monkeypatch.setattr(agent.final_check, "SandboxProcess", BrokenStart)
    monkeypatch.setattr(
        agent_mbpp,
        "LLMClient",
        _llm_class([_submit("def add(a, b):\n    return 0")], []),
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert sol.error is not None and "Budget exhausted" in sol.error
    assert len(sol.steps) == 1
    assert sol.steps[0].input_tokens > 0
    assert sol.steps[0].output_tokens > 0
    assert "could not run" in sol.steps[0].sandbox_output
    assert "worker did not start" in sol.steps[0].sandbox_output


def test_healthy_check_accepts_a_correct_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Control: with a healthy validation worker, the same one-shot
    # path must still succeed on a correct answer.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    monkeypatch.setattr(
        agent_mbpp,
        "LLMClient",
        _llm_class([_submit("def add(a, b):\n    return a + b")], []),
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is True
    assert "def add(a, b)" in sol.solution


def test_healthy_check_rejects_a_wrong_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Control: with a healthy worker, a wrong answer fails through the
    # ordinary rejection message, never the unavailable note.
    _write_task(tmp_path)
    models_file = _write_models(tmp_path, max_iterations=1)
    output = tmp_path / "solution.json"
    monkeypatch.setattr(
        agent_mbpp,
        "LLMClient",
        _llm_class([_submit("def add(a, b):\n    return 0")], []),
    )
    code = agent_mbpp.main(_argv(tmp_path, output, models_file))
    assert code == 0
    sol = _load(output)
    assert sol.success is False
    assert "rejected by the final check" in sol.steps[0].sandbox_output
    assert "could not run" not in sol.steps[0].sandbox_output
