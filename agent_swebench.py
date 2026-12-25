"""The SWE-bench CLI (T24): one dumped task in, one validated
``solution.json`` out — ``python -m agent_swebench``.

Order of operations: ALL inputs are validated first (task file,
models config, model name, sandbox config, and — for the local
``--no-docker`` default — the ``TESTBED_PATH`` environment) so bad
input never spawns a server. From the MCP connect onward every
failure becomes a FAILED ``SolutionOutput`` that is still saved; the
exit code stays 0 for any handled outcome. Exit codes: 0 = handled,
the artifact saved; 1 = an input error OR an output that cannot be
written; 2 = usage error (argparse's own).
"""

import argparse
import contextlib
import importlib
import json
import math
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

from agent.limits import Budget
from agent.loop import AgentLoop, ChatModel
from agent.task_prompt import build_swebench_task_prompt
from llm.client import LLMClient
from mcp_client.dispatcher import ToolDispatcher
from mcp_client.formatting import format_tool_result
from mcp_client.manager import MCPClientManager
from mcp_client.manual import generate_manual
from models import (
    MBPPTaskInput,
    SandboxConfig,
    SolutionOutput,
    SWEBenchTaskInput,
)
from sandbox.config import load_config
from sandbox.process import SandboxProcess
from solution_io import load_task, save_solution

LIMIT_KEYS = (
    "max_iterations",
    "max_input_tokens",
    "max_output_tokens",
    "max_time_seconds",
)

_RESCUE_SUFFIX = (
    "; partial patch captured from the testbed after the budget ran out"
)
_RESCUE_SKIPPED_SUFFIX = "; patch rescue skipped: task deadline reached"
_INTERRUPTED_RESCUE_SUFFIX = "; interrupted during patch rescue"

# Ruling N10: the image pull runs under this self-imposed cap.
PULL_CAP_S = 600
# The loop's own reserve (the Budget default in agent/limits.py):
# the task deadline keeps it for the save and the teardown too.
RESERVE_S = 15.0
# The patch rescue is one cheap call under a hard cap.
RESCUE_CAP_S = 5.0


class ToolEnvironmentError(RuntimeError):
    """The tool environment is unusable (a bad local TESTBED_PATH)."""


class InstanceContainer(Protocol):
    """The container surface run_task consumes (the T22 shape)."""

    id: str

    def copy_in(self, source: Path, destination: str) -> None: ...

    def remove(self) -> None: ...


def _deadline_error(remaining: float) -> str:
    """The honest failure message naming the seconds left."""
    return f"Task deadline exceeded: {remaining:.1f}s of the task budget left"


def server_command() -> str:
    """The swebench-tools MCP server as a shell command line.

    The script lives next to this module; the path is resolved to an
    absolute one at call time so tests can repoint it. Both parts are
    shlex-quoted: the manager splits the line with shlex again
    (mcp_client/manager.py), so a space in either path must survive.
    """
    script = Path(__file__).resolve().parent / "mcp_tools_swebench.py"
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"


def _positive_int(value: str) -> int:
    """argparse type for --max-iterations: a strict positive int."""
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid int value: {value!r}"
        ) from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """The MBPP flags plus the --docker / --no-docker mode switch."""
    parser = argparse.ArgumentParser(
        prog="agent_swebench",
        description=(
            "Solve one dumped SWE-bench task end to end and write the "
            "solution JSON."
        ),
    )
    parser.add_argument(
        "--task-file",
        type=Path,
        required=True,
        help="Path to the dumped SWE-bench task JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path of the solution JSON to write",
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Canonical model name from the models config",
    )
    parser.add_argument(
        "--provider-url",
        default=None,
        help=(
            "Bind this OpenAI-compatible base URL to the configured "
            "provider whose api_url matches it, or the one named by "
            "--provider (default: each provider's own api_url)"
        ),
    )
    parser.add_argument(
        "--provider",
        default=None,
        help=(
            "with --provider-url: the configured provider whose "
            "credentials and model alias to use at that URL"
        ),
    )
    parser.add_argument(
        "--max-iterations",
        type=_positive_int,
        default=None,
        help="Override limits.swebench.max_iterations from the config",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Path to the models config (default: models.json next to "
            "this module)"
        ),
    )
    parser.add_argument(
        "--sandbox-config",
        type=Path,
        default=None,
        help="Path to the sandbox config JSON (default: built-ins)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--docker",
        action="store_true",
        help="Run against the instance's Docker container",
    )
    mode.add_argument(
        "--no-docker",
        action="store_true",
        help=(
            "Run against the local testbed named by TESTBED_PATH (the default)"
        ),
    )
    return parser


def _load_models_config(path: Path) -> dict[str, Any]:
    """Read the models config and check the shape the CLI needs."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read models config {path}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON in models config {path}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"models config {path} must be a JSON object")
    limits = data.get("limits")
    swebench = limits.get("swebench") if isinstance(limits, dict) else None
    if not isinstance(swebench, dict):
        raise TypeError(f"models config {path}: missing limits.swebench")
    for key in LIMIT_KEYS:
        value = swebench.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"models config {path}: limits.swebench.{key} must be a number"
            )
    iterations = swebench["max_iterations"]
    if not isinstance(iterations, int):
        raise TypeError(
            f"models config {path}: limits.swebench.max_iterations"
            " must be an integer"
        )
    if iterations < 1:
        raise ValueError(
            f"models config {path}: limits.swebench.max_iterations"
            " must be >= 1"
        )
    for key in ("max_input_tokens", "max_output_tokens", "max_time_seconds"):
        value = swebench[key]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"models config {path}: limits.swebench.{key} must be"
                " a finite number > 0"
            )
    if not isinstance(data.get("models"), list):
        raise TypeError(f"models config {path}: 'models' must be a list")
    if not isinstance(data.get("providers"), list):
        raise TypeError(f"models config {path}: 'providers' must be a list")
    for entry in data["models"]:
        if not isinstance(entry, dict):
            raise TypeError(
                f"models config {path}: every models entry must be an object"
            )
        canonical = entry.get("canonical")
        if not isinstance(canonical, str) or not canonical:
            raise TypeError(
                f"models config {path}: every models entry needs a"
                " non-empty string canonical"
            )
        if not isinstance(entry.get("providers"), dict):
            raise TypeError(
                f"models config {path}: models entry '{canonical}'"
                " needs an object providers"
            )
    for item in data["providers"]:
        if not isinstance(item, dict):
            raise TypeError(
                f"models config {path}: every providers entry must be"
                " an object"
            )
    return data


def _fail(message: str) -> int:
    """Report one input error; the CLI exits 1."""
    print(f"agent_swebench: {message}", file=sys.stderr)
    return 1


def failed_solution(
    task: SWEBenchTaskInput, started: float, exc: BaseException
) -> SolutionOutput:
    """The FAILED record for a failure from the MCP connect onward."""
    return SolutionOutput(
        task_id=str(task.instance_id),
        benchmark="swebench",
        success=False,
        solution="",
        iterations=0,
        total_requests=0,
        total_input_tokens=0,
        total_output_tokens=0,
        total_time_seconds=time.monotonic() - started,
        steps=[],
        error=str(exc) or type(exc).__name__,
    )


def write_eval_script(task: SWEBenchTaskInput, directory: Path) -> Path:
    """Write eval.sh VERBATIM into directory (raw \\r kept)."""
    path = directory / "eval.sh"
    path.write_bytes(task.eval_script.encode("utf-8"))
    return path


def container_runtime() -> ModuleType:
    """The docker_env module, imported lazily (tests fake this)."""
    return importlib.import_module("docker_env")


@contextlib.contextmanager
def tool_environment(
    docker: bool, eval_script_path: Path, container: object = None
) -> Iterator[None]:
    """Export the env channel around the connect call, restore on exit.

    Docker mode sets AGENT_CONTAINER, TESTBED_PATH=/testbed and
    EVAL_SCRIPT_PATH. Local mode REMOVES AGENT_CONTAINER, sets
    EVAL_SCRIPT_PATH and requires TESTBED_PATH to name an existing
    directory (ToolEnvironmentError otherwise).
    """
    wanted: dict[str, str | None] = {"EVAL_SCRIPT_PATH": str(eval_script_path)}
    if docker:
        if container is None:
            raise ValueError("docker mode needs a container name")
        wanted["AGENT_CONTAINER"] = str(container)
        wanted["TESTBED_PATH"] = "/testbed"
    else:
        wanted["AGENT_CONTAINER"] = None
        testbed = os.environ.get("TESTBED_PATH")
        if testbed is None or not Path(testbed).is_dir():
            raise ToolEnvironmentError(
                "local mode needs TESTBED_PATH to name an existing "
                f"directory, got {testbed!r}"
            )
    previous = {key: os.environ.get(key) for key in wanted}
    try:
        for key, value in wanted.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def rescue_patch(
    mgr: MCPClientManager, result: SolutionOutput, remaining: float
) -> None:
    """Capture the testbed patch after a budget outcome (N3, N11).

    Only a loop end with success False, an EMPTY solution and an error
    starting with "Budget exhausted" or "Budget exceeded: hard" is
    rescued: get_patch runs through the manager under
    min(RESCUE_CAP_S, remaining - RESERVE_S) seconds, its text is
    accepted only when it carries a "diff --git" marker; success stays
    False and the budget error gains the suffix. When only the reserve
    remains the rescue is skipped and the error gains the skip suffix
    (the budget reason stays first). Provider failures, crashes,
    timeouts and non-empty solutions are never rescued; any failure of
    the call leaves the result untouched.
    """
    if result.success or result.solution:
        return
    error = result.error or ""
    if not error.startswith(("Budget exhausted", "Budget exceeded: hard")):
        return
    if remaining <= RESERVE_S:
        result.error = error + _RESCUE_SKIPPED_SUFFIX
        return
    timeout = min(RESCUE_CAP_S, remaining - RESERVE_S)
    try:
        text = format_tool_result(
            mgr.call_tool("get_patch", {}, timeout=timeout), cap=None
        )
    except Exception:  # noqa: BLE001 — any failure leaves it untouched
        return
    if "diff --git" not in text:
        return
    result.solution = text
    result.error = error + _RESCUE_SUFFIX


def run_task(
    *,
    task: SWEBenchTaskInput,
    llm: ChatModel,
    cfg: SandboxConfig,
    limits: Mapping[str, Any],
    model: str,
    output: Path,
    docker: bool,
) -> SolutionOutput:
    """Run one SWE-bench task end to end. Never raises except when the
    artifact cannot be written — that error is re-raised AFTER the
    suppressed teardown.

    Everything from the MCP connect onward becomes a FAILED
    ``SolutionOutput`` (still saved) on failure. One deadline is taken
    at entry, entry + limits["max_time_seconds"]: the pull is charged
    against it under the cap (skipped when it cannot fit), the loop
    receives only the remaining time, the saved elapsed time includes
    the setup, and the patch rescue runs bounded or is skipped. The
    solution is saved BEFORE teardown; teardown errors are suppressed,
    and only objects that were actually created are torn down. In
    docker mode the container is removed and the previous SIGTERM
    handler restored through the callback install_sigterm_handler
    returned, before the temp directory goes (each cleanup call
    isolated). An interrupt (KeyboardInterrupt/SystemExit) during the
    patch rescue keeps the loop's result — marked with the
    interruption suffix — which is saved and torn down before the
    interrupt is re-raised.
    """
    started = time.monotonic()
    deadline = started + limits["max_time_seconds"]
    mgr: MCPClientManager | None = None
    sbx: SandboxProcess | None = None
    eval_dir: Path | None = None
    docker_runtime: ModuleType | None = None
    container: InstanceContainer | None = None
    restore: Callable[[], None] | None = None
    solution: SolutionOutput
    interrupt: BaseException | None = None
    try:
        eval_dir = Path(tempfile.mkdtemp(prefix="agent_swebench_"))
        eval_script = write_eval_script(task, eval_dir)
        mgr = MCPClientManager()
        if docker:
            docker_runtime = container_runtime()
            # Hygiene only: a broken sweep never stops the run.
            try:
                docker_runtime.startup_sweep()
            except Exception as exc:  # noqa: BLE001 — best effort
                print(f"agent_swebench: sweep failed: {exc}", file=sys.stderr)
            if not docker_runtime.image_present(task.docker_image):
                remaining = deadline - time.monotonic()
                timeout = min(PULL_CAP_S, remaining - RESERVE_S)
                if timeout <= 0:
                    raise RuntimeError(_deadline_error(remaining))
                docker_runtime.pull_image(task.docker_image, timeout=timeout)
            run_id = re.sub(
                r"[^A-Za-z0-9_.-]",
                "_",
                f"{task.instance_id}-{int(time.time())}",
            )
            started_container = docker_runtime.start_instance_container(
                task, run_id, selfdestruct_s=960
            )
            container = started_container
            restore = docker_runtime.install_sigterm_handler([container])
            started_container.copy_in(eval_script, "/eval.sh")
            with tool_environment(True, Path("/eval.sh"), container.id):
                mgr.connect_stdio(server_command())
        else:
            with tool_environment(docker, eval_script):
                mgr.connect_stdio(server_command())
        tools = mgr.list_tools()
        manual = generate_manual(
            tools, mgr.list_resources(), mgr.list_prompts(), cfg
        )
        sbx = SandboxProcess(cfg, tools, ToolDispatcher(mgr, tools))
        # No final validator: SWE-bench has no final-check gate.
        remaining = deadline - time.monotonic()
        if remaining <= RESERVE_S:
            # Cannot fund a first step: the model is never called.
            raise RuntimeError(_deadline_error(remaining))
        loop_limits = {**limits, "max_time_seconds": remaining}
        loop = AgentLoop(
            llm, sbx, manual, loop_limits, model, None, clock=time.monotonic
        )
        solution = loop.run(
            build_swebench_task_prompt(task),
            "swebench",
            str(task.instance_id),
        )
        # The saved time covers the whole task, setup included.
        solution.total_time_seconds = max(
            solution.total_time_seconds, time.monotonic() - started
        )
        try:
            rescue_patch(mgr, solution, deadline - time.monotonic())
        except (KeyboardInterrupt, SystemExit) as exc:
            # The loop's work stands: keep its record, mark the
            # interruption, save, tear down, re-raise below.
            solution.error = (
                solution.error or ""
            ) + _INTERRUPTED_RESCUE_SUFFIX
            interrupt = exc
    except (
        Exception,  # noqa: BLE001 — never raising is the contract
        KeyboardInterrupt,
        SystemExit,
    ) as exc:
        solution = failed_solution(task, started, exc)
    # The artifact write IS the delivery: a failed save is re-raised
    # after the teardown below (BaseException, so an interrupt during
    # the save is not lost either). A rescue interrupt re-raises the
    # same way once the artifact is out and the teardown has run.
    failure: BaseException | None = interrupt
    try:
        save_solution(solution, output)
    except BaseException as exc:  # noqa: BLE001 — re-raised below
        failure = exc
    if sbx is not None:
        with contextlib.suppress(Exception):
            sbx.shutdown()
    if mgr is not None:
        with contextlib.suppress(Exception):
            mgr.close()
    if container is not None:
        with contextlib.suppress(Exception):
            container.remove()
    if restore is not None:
        with contextlib.suppress(Exception):
            restore()
    if eval_dir is not None:
        with contextlib.suppress(OSError):
            shutil.rmtree(eval_dir)
    if failure is not None:
        raise failure
    return solution


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, validate every input, then run the task."""
    parser = build_parser()
    args = parser.parse_args(argv)
    docker = args.docker  # --no-docker is the default

    try:
        task = load_task(args.task_file)
    except (OSError, TypeError, ValueError) as exc:
        return _fail(f"cannot load task: {exc}")
    if isinstance(task, MBPPTaskInput):
        return _fail(f"{args.task_file}: not a SWE-bench task (task_id)")

    config_path = (
        args.config
        if args.config is not None
        else Path(__file__).resolve().parent / "models.json"
    )
    try:
        config = _load_models_config(config_path)
    except (TypeError, ValueError) as exc:
        return _fail(str(exc))

    canonical = {
        entry.get("canonical")
        for entry in config["models"]
        if isinstance(entry, dict)
    }
    if args.model_name not in canonical:
        return _fail(
            f"unknown model '{args.model_name}': not in {config_path}"
        )
    # An explicitly empty URL passes `is not None` and would blank
    # every endpoint: refuse it as the input error it is.
    if args.provider_url is not None and not args.provider_url.strip():
        return _fail(
            "--provider-url is empty; give a base URL or omit the flag"
        )
    if args.provider is not None and args.provider_url is None:
        return _fail(
            "--provider needs --provider-url; without an endpoint "
            "override each provider uses its own api_url"
        )
    if not docker:
        testbed = os.environ.get("TESTBED_PATH")
        if testbed is None or not Path(testbed).is_dir():
            return _fail(
                "local mode needs TESTBED_PATH to name an existing "
                f"directory, got {testbed!r}"
            )

    try:
        llm = LLMClient(
            config,
            provider_url=args.provider_url,
            provider=args.provider,
        )
    except Exception as exc:  # noqa: BLE001 — an input error, reported
        return _fail(f"cannot build the LLM client: {exc}")

    try:
        cfg = load_config(args.sandbox_config)
    except (OSError, ValueError) as exc:
        return _fail(f"cannot load the sandbox config: {exc}")

    limits: dict[str, Any] = dict(config["limits"]["swebench"])
    if args.max_iterations is not None:
        limits["max_iterations"] = args.max_iterations
    # A throwaway Budget rejects limits that could only fail inside
    # the run — before any server starts. The REAL Budget stays where
    # the plan puts it: inside the loop (the deadline).
    try:
        Budget(
            limits["max_iterations"],
            limits["max_input_tokens"],
            limits["max_output_tokens"],
            limits["max_time_seconds"],
        )
    except ValueError as exc:
        return _fail(f"impossible limits in {config_path}: {exc}")

    try:
        run_task(
            task=task,
            llm=llm,
            cfg=cfg,
            limits=limits,
            model=args.model_name,
            output=args.output,
            docker=docker,
        )
    except BaseException as exc:  # noqa: BLE001 — the failed delivery
        return _fail(
            f"cannot save {args.output}: {str(exc) or type(exc).__name__}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
