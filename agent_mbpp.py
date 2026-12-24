"""The MBPP CLI (T19): one dumped task in, one validated
``solution.json`` out — ``python -m agent_mbpp``.

Order of operations: ALL inputs are validated first (task file,
models config, model name, sandbox config) so bad input never spawns
a server. From the MCP connect onward every failure becomes a FAILED
``SolutionOutput`` that is still saved; the exit code stays 0 for any
handled outcome. Exit codes: 0 = handled, the artifact saved; 1 = an
input error OR an output (the solution or the optional final-check
log) that cannot be written; 2 = usage error (argparse's own).
"""

import argparse
import contextlib
import json
import math
import os
import shlex
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent.final_check import (
    FINAL_CHECK_ARMS,
    FinalCheckLog,
    build_final_validator,
    build_mcp_final_validator,
)
from agent.limits import Budget
from agent.loop import AgentLoop, ChatModel
from agent.task_prompt import build_mbpp_task_prompt
from llm.client import LLMClient
from mcp_client.dispatcher import ToolDispatcher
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


def server_command() -> str:
    """The mbpp-tools MCP server as a shell command line.

    The script lives next to this module; the path is resolved to an
    absolute one at call time so tests can repoint it. Both parts are
    shlex-quoted: the manager splits the line with shlex again
    (mcp_client/manager.py), so a space in either path must survive.
    """
    script = Path(__file__).resolve().parent / "mcp_tools_mbpp.py"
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent_mbpp",
        description=(
            "Solve one dumped MBPP task end to end and write the "
            "solution JSON."
        ),
    )
    parser.add_argument(
        "--task-file",
        type=Path,
        required=True,
        help="Path to the dumped MBPP task JSON",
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
        help="Override limits.mbpp.max_iterations from the config",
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
    parser.add_argument(
        "--final-check",
        choices=FINAL_CHECK_ARMS,
        default="sandbox",
        help=(
            "Final-answer validation arm: a fresh sandbox per check "
            "(default) or the run_tests MCP tool"
        ),
    )
    parser.add_argument(
        "--final-check-log",
        type=Path,
        default=None,
        help="Optional sidecar JSON with the final-check counters",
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
    mbpp = limits.get("mbpp") if isinstance(limits, dict) else None
    if not isinstance(mbpp, dict):
        raise TypeError(f"models config {path}: missing limits.mbpp")
    for key in LIMIT_KEYS:
        value = mbpp.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"models config {path}: limits.mbpp.{key} must be a number"
            )
    iterations = mbpp["max_iterations"]
    if not isinstance(iterations, int):
        raise TypeError(
            f"models config {path}: limits.mbpp.max_iterations must"
            " be an integer"
        )
    if iterations < 1:
        raise ValueError(
            f"models config {path}: limits.mbpp.max_iterations must be >= 1"
        )
    for key in ("max_input_tokens", "max_output_tokens", "max_time_seconds"):
        value = mbpp[key]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"models config {path}: limits.mbpp.{key} must be a"
                " finite number > 0"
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
    print(f"agent_mbpp: {message}", file=sys.stderr)
    return 1


def _failed_solution(
    task: MBPPTaskInput, started: float, exc: BaseException
) -> SolutionOutput:
    """The FAILED record for a failure from the MCP connect onward."""
    return SolutionOutput(
        task_id=str(task.task_id),
        benchmark="mbpp",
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


def _write_final_check_log(path: Path, arm: str, log: FinalCheckLog) -> None:
    """Write the final-check sidecar atomically (tmp sibling,
    os.replace), like save_solution."""
    target = Path(path)
    payload = json.dumps({"arm": arm, **log.to_dict()}, indent=2) + "\n"
    temp = target.with_suffix(target.suffix + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temp.write_text(payload, encoding="utf-8")
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    os.replace(temp, target)


def run_task(
    *,
    task: MBPPTaskInput,
    llm: ChatModel,
    cfg: SandboxConfig,
    limits: Mapping[str, Any],
    model: str,
    output: Path,
    final_check: str = "sandbox",
    final_check_log: Path | None = None,
) -> SolutionOutput:
    """Run one MBPP task end to end. Never raises except when an
    output cannot be written — that error is re-raised AFTER the
    suppressed teardown.

    Everything from the MCP connect onward becomes a FAILED
    ``SolutionOutput`` (still saved) on failure. The solution is saved
    BEFORE teardown, then the optional final-check log; teardown
    errors are suppressed, and only objects that were actually created
    are torn down.
    """
    started = time.monotonic()
    mgr: MCPClientManager | None = None
    sbx: SandboxProcess | None = None
    log = FinalCheckLog()
    solution: SolutionOutput
    try:
        mgr = MCPClientManager()
        mgr.connect_stdio(server_command())
        tools = mgr.list_tools()
        manual = generate_manual(
            tools, mgr.list_resources(), mgr.list_prompts(), cfg
        )
        dispatcher = ToolDispatcher(mgr, tools)
        sbx = SandboxProcess(cfg, tools, dispatcher)
        budget = Budget(
            limits["max_iterations"],
            limits["max_input_tokens"],
            limits["max_output_tokens"],
            limits["max_time_seconds"],
        )
        if final_check == "mcp":
            validator = build_mcp_final_validator(
                dispatcher,
                task.test_imports,
                task.test_list,
                budget.deadline,
                log=log,
            )
        else:
            validator = build_final_validator(
                cfg,
                task.test_imports,
                task.test_list,
                budget.deadline,
                log=log,
            )
        loop = AgentLoop(llm, sbx, manual, limits, model, validator)
        solution = loop.run(
            build_mbpp_task_prompt(task), "mbpp", str(task.task_id)
        )
    except (
        Exception,  # noqa: BLE001 — never raising is the contract
        KeyboardInterrupt,
        SystemExit,
    ) as exc:
        solution = _failed_solution(task, started, exc)
    # The artifact writes ARE the delivery: a failed save is re-raised
    # after the teardown below (BaseException, so an interrupt during
    # a save is not lost either).
    failure: BaseException | None = None
    try:
        save_solution(solution, output)
        if final_check_log is not None:
            _write_final_check_log(final_check_log, final_check, log)
    except BaseException as exc:  # noqa: BLE001 — re-raised below
        failure = exc
    if sbx is not None:
        with contextlib.suppress(Exception):
            sbx.shutdown()
    if mgr is not None:
        with contextlib.suppress(Exception):
            mgr.close()
    if failure is not None:
        raise failure
    return solution


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, validate every input, then run the task."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        task = load_task(args.task_file)
    except (OSError, TypeError, ValueError) as exc:
        return _fail(f"cannot load task: {exc}")
    if isinstance(task, SWEBenchTaskInput):
        return _fail(f"{args.task_file}: not an MBPP task (instance_id)")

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

    limits: dict[str, Any] = dict(config["limits"]["mbpp"])
    if args.max_iterations is not None:
        limits["max_iterations"] = args.max_iterations
    # A throwaway Budget rejects limits that could only fail inside
    # the run — before any server starts. The REAL Budget stays where
    # the plan puts it: immediately before loop.run (the deadline).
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
            final_check=args.final_check,
            final_check_log=args.final_check_log,
        )
    except BaseException as exc:  # noqa: BLE001 — the failed delivery
        return _fail(
            f"cannot save {args.output}: {str(exc) or type(exc).__name__}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
