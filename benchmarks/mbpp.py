"""The MBPP benchmark: selection, agent argv, run facts and preflight."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarks.cli import (
    add_agent_arg,
    add_config,
    add_label,
    add_max_total_runs,
    add_model,
    add_n_tasks,
    add_pause,
    add_provider_cooldown,
    add_seeds,
    budget_check,
    daemon_check,
    git_check,
    model_keys_check,
)
from benchmarks.moulinette import (
    Grader,
    GraderError,
    GraderNotFound,
    moulinette_dir,
    repo_root,
)
from benchmarks.outcomes import RunFacts
from benchmarks.profile import BenchProfile
from benchmarks.records import (
    DEVLOG_COLUMNS,
    DEVLOG_HEADER,
    RunKey,
    render_row,
)
from benchmarks.report import final_check_section
from benchmarks.splits import (
    DATASET_RELATIVE,
    dataset_digest,
    sample_keys,
    split_ids,
    split_names,
)
from models import SolutionOutput

if TYPE_CHECKING:
    from benchmarks.runner import BenchConfig, RunContext


def mbpp_select(args: Namespace, moulinette: Path) -> list[RunKey]:
    """The batch's keys, after the dataset and n-tasks refusals."""
    try:
        present = split_names(moulinette)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read the dataset: {exc}") from None
    if args.split not in present:
        raise ValueError(
            f"unknown split {args.split!r}: dataset has {', '.join(present)}"
        )
    try:
        pool = split_ids(moulinette, args.split)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read the dataset: {exc}") from None
    if not 1 <= args.n_tasks <= len(pool):
        raise ValueError(
            f"--n-tasks must be between 1 and {len(pool)} for split "
            f"{args.split}, got {args.n_tasks}"
        )
    return sample_keys(
        pool,
        args.label,
        args.split,
        args.model,
        args.artifacts_dir,
        args.seeds,
        args.n_tasks,
    )


def mbpp_agent_argv(
    cfg: BenchConfig, task_file: Path, solution_file: Path, run_dir: Path
) -> list[str]:
    """The agent process's command line for one MBPP run."""
    return [
        sys.executable,
        "-m",
        cfg.agent_module,
        "--task-file",
        str(task_file),
        "--output",
        str(solution_file),
        "--model-name",
        cfg.model,
        "--final-check",
        cfg.final_check,
        "--final-check-log",
        str(run_dir / "final_check.json"),
        *cfg.agent_args,
    ]


def mbpp_build_facts(ctx: RunContext) -> RunFacts:
    """Run the agent and grade its solution into one run's facts."""
    ctx.agent_outcome = ctx.agent()
    ctx.solution = _load_solution(ctx.solution_file)
    ctx.sidecar = _load_sidecar(ctx.run_dir / "final_check.json")
    if ctx.solution is not None:
        ctx.grader = ctx.validate(
            ctx.solution_file, log_to=ctx.run_dir / "validate.txt"
        )
        probes = _probe_false_rejections(ctx, ctx.sidecar)
        if probes is not None:
            ctx.false_rejections, ctx.false_rejection_unknown = probes
    agent_out = ctx.agent_outcome
    return RunFacts(
        exit_code=agent_out.exit_code if agent_out else None,
        timed_out=agent_out.timed_out if agent_out else False,
        solution=ctx.solution,
        grader=ctx.grader,
        dump_error=ctx.dump_error,
    )


def mbpp_add_arguments(parser: ArgumentParser) -> None:
    """The run flags, in the MBPP CLI's historical order."""
    add_label(parser)
    parser.add_argument("--split", required=True)
    add_seeds(parser)
    add_model(parser)
    add_n_tasks(parser)
    parser.add_argument(
        "--final-check", choices=("sandbox", "mcp"), default="sandbox"
    )
    add_agent_arg(parser)
    add_config(parser)
    add_pause(parser)
    add_provider_cooldown(parser)
    add_max_total_runs(parser)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--no-false-rejection-check", action="store_true")


def mbpp_preflight_checks(args: Namespace) -> list[tuple[bool, str]]:
    """Every MBPP preflight check, in the CLI's historical order."""
    repo = repo_root()
    results: list[tuple[bool, str]] = []
    moulinette: Path | None = None
    try:
        moulinette = moulinette_dir(args.moulinette_dir)
        results.append((True, f"grader dir: OK {moulinette}"))
    except GraderNotFound as exc:
        results.append((False, f"grader dir: FAIL {exc}"))
    grader = Grader(moulinette) if moulinette is not None else None
    results.append(daemon_check(grader))
    results.append(_dataset_check(moulinette))
    results.append(model_keys_check(repo, args.model))
    results.append(_agent_cli_check(repo))
    results.append(git_check(repo))
    results.append(budget_check(args))
    results.append(_grader_check(grader, moulinette, args))
    return results


def agent_cli_help(repo: Path) -> tuple[int, str]:
    """Exit code and text of `python -m agent_mbpp --help`."""
    proc = subprocess.run(
        [sys.executable, "-m", "agent_mbpp", "--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def _dataset_check(moulinette: Path | None) -> tuple[bool, str]:
    if moulinette is None:
        return (False, "dataset: FAIL no grader dir")
    try:
        names = split_names(moulinette)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return (False, f"dataset: FAIL cannot read the dataset: {exc}")
    parts = []
    for name in names:
        try:
            parts.append(f"{name}={len(split_ids(moulinette, name))}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return (False, f"dataset: FAIL split {name}: {exc}")
    return (True, "dataset: OK " + " ".join(parts))


def _agent_cli_check(repo: Path) -> tuple[bool, str]:
    code, text = agent_cli_help(repo)
    if code == 0 and "--final-check" in text:
        return (True, "agent cli: OK --help exits 0, lists --final-check")
    if code == 0:
        return (False, "agent cli: FAIL --help lists no --final-check")
    return (
        False,
        f"agent cli: FAIL python -m agent_mbpp --help exits {code}",
    )


def _grader_check(
    grader: Grader | None,
    moulinette: Path | None,
    args: Namespace,
) -> tuple[bool, str]:
    if args.skip_grader_check:
        return (True, "grader check: OK skipped")
    if grader is None or moulinette is None:
        return (False, "grader check: FAIL no grader dir")
    directory = args.artifacts_dir / "preflight"
    task_file = directory / "task.json"
    solution_file = directory / "solution.json"
    try:
        grader.dump("mbpp", 11, task_file)
        code = _dataset_code(moulinette, 11)
        solution_file.write_text(
            json.dumps(_dummy_solution(code)),
            encoding="utf-8",
        )
        verdict = grader.validate("mbpp", task_file, solution_file)
    except (GraderError, OSError, ValueError, KeyError) as exc:
        return (False, f"grader check: FAIL {exc}")
    if verdict.overall is True:
        return (True, "grader check: OK Overall: PASSED")
    if verdict.overall is False:
        return (False, "grader check: FAIL Overall: FAILED")
    return (False, "grader check: FAIL no Overall line in the output")


def _dataset_code(moulinette: Path, task_id: int) -> str:
    path = moulinette / DATASET_RELATIVE
    tasks = json.loads(path.read_text(encoding="utf-8"))
    for task in tasks:
        if int(task["task_id"]) == task_id:
            return str(task["code"])
    raise ValueError(f"task {task_id} has no code in the dataset")


def _dummy_solution(code: str) -> dict[str, object]:
    return {
        "task_id": "11",
        "benchmark": "mbpp",
        "success": True,
        "solution": code,
        "iterations": 1,
        "total_requests": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time_seconds": 0.0,
        "error": None,
    }


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _load_solution(path: Path) -> SolutionOutput | None:
    data = _read_json_object(path)
    if data is None:
        return None
    try:
        return SolutionOutput.model_validate(data)
    except ValueError:
        return None


def _load_sidecar(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "arm": data["arm"],
        "checks": int(data["checks"]),
        "rejections": int(data["rejections"]),
        "infra_failures": int(data["infra_failures"]),
        "durations_ms": [int(ms) for ms in data["durations_ms"]],
        "rejected": list(data["rejected"]),
    }


def _probe_false_rejections(
    ctx: RunContext,
    sidecar: dict[str, Any] | None,
) -> tuple[int, int] | None:
    """(false rejections, undecided rechecks), or None when not measured."""
    if sidecar is None or not ctx.cfg.check_false_rejections:
        return None
    raw = _read_json_object(ctx.solution_file)
    if raw is None:
        return None
    try:
        return _run_probes(ctx, sidecar, raw)
    except Exception:  # noqa: BLE001 — a probe crash is diagnostic only
        return None


def _run_probes(
    ctx: RunContext,
    sidecar: dict[str, Any],
    raw: dict[str, Any],
) -> tuple[int, int]:
    false_count = unknown = 0
    for index, rejection in enumerate(sidecar["rejected"], start=1):
        probe = dict(raw)
        probe["solution"] = rejection["answer"]
        probe["success"] = True
        probe["error"] = None
        probe_file = ctx.run_dir / f"rejected_check_{index}.json"
        probe_file.write_text(json.dumps(probe), encoding="utf-8")
        try:
            verdict = ctx.validate(probe_file, skip_metrics=True)
        except Exception:  # noqa: BLE001 — a failed probe is undecided
            unknown += 1
            continue
        if verdict.overall is True:
            false_count += 1
        elif verdict.overall is None:
            unknown += 1
    return false_count, unknown


MBPP_PROFILE = BenchProfile(
    name="mbpp",
    agent_module="agent_mbpp",
    cli_description="Run, record and report MBPP bench batches.",
    run_help="Run a batch of MBPP tasks and record every run",
    artifacts_dir_name="mbpp_bench",
    devlog_file_name="mbpp_devlog.md",
    devlog_title=DEVLOG_HEADER,
    devlog_columns=DEVLOG_COLUMNS,
    devlog_row=render_row,
    targets=(0.80, 100.0),
    final_check_section=final_check_section,
    dataset_digest=dataset_digest,
    select=mbpp_select,
    agent_argv=mbpp_agent_argv,
    build_facts=mbpp_build_facts,
    add_arguments=mbpp_add_arguments,
    preflight_checks=mbpp_preflight_checks,
)

PROFILE = MBPP_PROFILE
