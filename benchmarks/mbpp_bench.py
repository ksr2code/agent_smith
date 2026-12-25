"""The MBPP bench CLI: preflight, run, report, compare, sync, ledger."""

import argparse
import json
import os
import subprocess
import sys
from argparse import _SubParsersAction
from pathlib import Path
from typing import Any

from benchmarks.moulinette import (
    Grader,
    GraderError,
    GraderNotFound,
    default_docker_host,
    moulinette_dir,
    repo_root,
)
from benchmarks.records import (
    BatchLocked,
    RunRecord,
    append_devlog_rows,
    append_event,
    batch_lock,
    iter_records,
    rows_missing_from_devlog,
    runs_used,
)
from benchmarks.report import (
    compare,
    render_comparison,
    render_summary,
    summarize,
)
from benchmarks.runner import (
    TIMEOUT_MARGIN_S,
    AgentCommand,
    BenchConfig,
    BudgetExceeded,
    DirtyTree,
    arm_mismatches,
    git_state,
    plan_batch,
    read_limits,
    run_batch,
)
from benchmarks.splits import DATASET_RELATIVE, split_ids

DEFAULT_CEILING = 120


def agent_command_for(cfg: BenchConfig) -> AgentCommand:
    """The agent seam: returns the runner's real spawn command."""
    return cfg.agent_command()


def agent_cli_help(repo: Path) -> tuple[int, str]:
    """Exit code and text of `python -m agent_mbpp --help` (test seam)."""
    proc = subprocess.run(
        [sys.executable, "-m", "agent_mbpp", "--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def main(argv: list[str] | None = None) -> int:
    """Parse argv, dispatch one subcommand, return the exit code."""
    args = _parser().parse_args(argv)
    try:
        return args.func(args)
    except BudgetExceeded as exc:
        print(
            f"error: the planned batch exceeds the budget: {exc}",
            file=sys.stderr,
        )
        return 2
    except DirtyTree as exc:
        print(
            f"error: {exc} — pass --allow-dirty to measure anyway",
            file=sys.stderr,
        )
        return 2
    except GraderNotFound as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BatchLocked as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


def _cmd_run(args: argparse.Namespace) -> int:
    repo = repo_root()
    moulinette = moulinette_dir(args.moulinette_dir)
    message = _run_refusal(args, moulinette, repo)
    if message is not None:
        print(f"error: {message}", file=sys.stderr)
        return 2
    key_refusal = _api_key_refusal(repo, args.model)
    if key_refusal is not None:
        print(f"error: {key_refusal}", file=sys.stderr)
        return 2
    config = args.config if args.config is not None else repo / "models.json"
    try:
        limits = read_limits(config, "mbpp")
    except (OSError, ValueError) as exc:
        print(f"error: cannot read the models config: {exc}", file=sys.stderr)
        return 2
    cfg = BenchConfig(
        repo_root=repo,
        artifacts_dir=args.artifacts_dir,
        devlog_path=args.devlog,
        moulinette=moulinette,
        label=args.label,
        split=args.split,
        model=args.model,
        final_check=args.final_check,
        agent_args=list(args.agent_arg or []),
        agent_timeout_s=float(limits["max_time_seconds"]) + TIMEOUT_MARGIN_S,
        pause_s=args.pause,
        provider_cooldown_s=args.provider_cooldown,
        max_total_runs=args.max_total_runs,
        check_false_rejections=not args.no_false_rejection_check,
        allow_dirty=args.allow_dirty,
    )
    grader = Grader(moulinette)
    agent = agent_command_for(cfg)
    keys = plan_batch(cfg, args.seeds, args.n_tasks)
    result = run_batch(
        cfg,
        keys,
        grader=grader,
        agent=agent,
        git_state_fn=git_state,
        on_record=lambda record: print(_run_line(record), flush=True),
    )
    for stored, count in sorted(arm_mismatches(cfg).items()):
        print(
            f"warning: {count} completed run(s) under label "
            f"'{args.label}' were measured with final check "
            f"'{stored}'; this batch asked for '{args.final_check}'. "
            "They are kept unchanged — a different arm needs a "
            "different label.",
            file=sys.stderr,
        )
    passed = sum(1 for r in result.records if r.outcome == "pass")
    failed = len(result.records) - passed
    print(
        f"Batch: {len(result.records)} runs, {passed} passed, {failed} failed"
    )
    return result.exit_code


def _run_refusal(
    args: argparse.Namespace, moulinette: Path, repo: Path
) -> str | None:
    """Why the batch may not start, or None when it may."""
    try:
        splits = _dataset_splits(moulinette)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f"cannot read the dataset: {exc}"
    if args.split not in splits:
        return f"unknown split {args.split!r}: dataset has {', '.join(splits)}"
    try:
        pool = split_ids(moulinette, args.split)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f"cannot read the dataset: {exc}"
    if not 1 <= args.n_tasks <= len(pool):
        return (
            f"--n-tasks must be between 1 and {len(pool)} for split "
            f"{args.split}, got {args.n_tasks}"
        )
    try:
        data = _models_config(repo)
    except (OSError, ValueError, TypeError) as exc:
        return f"cannot read models.json: {exc}"
    names = {
        str(item.get("canonical"))
        for item in data.get("models", [])
        if isinstance(item, dict)
    }
    if args.model not in names:
        return f"model {args.model!r} not in models.json"
    return None


def _run_line(record: RunRecord) -> str:
    return (
        f"{record.run_id} {record.outcome} "
        f"wall={record.wall_seconds:.1f}s "
        f"in={_optional(record.input_tokens)}/"
        f"out={_optional(record.output_tokens)} "
        f"req={_optional(record.requests)}"
    )


def _cmd_report(args: argparse.Namespace) -> int:
    summary = summarize(iter_records(args.artifacts_dir, args.label))
    summary["label"] = args.label
    print(render_summary(summary))
    _write_json(summary, args.out)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    comparison = compare(
        iter_records(args.artifacts_dir, args.a),
        iter_records(args.artifacts_dir, args.b),
    )
    comparison["label_a"] = args.a
    comparison["label_b"] = args.b
    print(render_comparison(comparison))
    _write_json(comparison, args.out)
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    records = _all_records(args.artifacts_dir)
    missing = rows_missing_from_devlog(args.devlog, records)
    append_devlog_rows(args.devlog, missing)
    print(f"sync: {len(missing)} devlog rows appended")
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    ledger = args.artifacts_dir / "ledger.jsonl"
    if args.add_manual is not None and args.add_manual <= 0:
        print(
            f"error: --add-manual must be a positive count, "
            f"got {args.add_manual}",
            file=sys.stderr,
        )
        return 2
    if args.add_manual is not None:
        with batch_lock(args.artifacts_dir):
            append_event(
                ledger,
                {"event": "manual", "n": args.add_manual, "note": args.note},
            )
    used = runs_used(ledger)
    left = args.max_total_runs - used
    print(f"ledger: {used}/{args.max_total_runs} used, {left} remaining")
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    results = _preflight_checks(args)
    for _, line in results:
        print(line)
    return 0 if all(ok for ok, _ in results) else 1


def _preflight_checks(
    args: argparse.Namespace,
) -> list[tuple[bool, str]]:
    repo = repo_root()
    results: list[tuple[bool, str]] = []
    moulinette: Path | None = None
    try:
        moulinette = moulinette_dir(args.moulinette_dir)
        results.append((True, f"grader dir: OK {moulinette}"))
    except GraderNotFound as exc:
        results.append((False, f"grader dir: FAIL {exc}"))
    grader = Grader(moulinette) if moulinette is not None else None
    results.append(_daemon_check(grader))
    results.append(_dataset_check(moulinette))
    results.append(_model_keys_check(repo, args.model))
    results.append(_agent_cli_check(repo))
    results.append(_git_check(repo))
    results.append(_budget_check(args))
    results.append(_grader_check(grader, moulinette, args))
    return results


def _daemon_check(grader: Grader | None) -> tuple[bool, str]:
    host = os.environ.get("DOCKER_HOST") or default_docker_host() or "unset"
    if grader is None:
        return (False, "docker daemon: FAIL no grader dir")
    try:
        grader.ping()
    except GraderError as exc:
        return (False, f"docker daemon: FAIL DOCKER_HOST={host}: {exc}")
    return (True, f"docker daemon: OK DOCKER_HOST={host}")


def _dataset_check(moulinette: Path | None) -> tuple[bool, str]:
    if moulinette is None:
        return (False, "dataset: FAIL no grader dir")
    try:
        names = _dataset_splits(moulinette)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return (False, f"dataset: FAIL cannot read the dataset: {exc}")
    parts = []
    for name in names:
        try:
            parts.append(f"{name}={len(split_ids(moulinette, name))}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return (False, f"dataset: FAIL split {name}: {exc}")
    return (True, "dataset: OK " + " ".join(parts))


def _dataset_splits(moulinette: Path) -> list[str]:
    path = moulinette / DATASET_RELATIVE
    tasks = json.loads(path.read_text(encoding="utf-8"))
    return sorted({str(task["split"]) for task in tasks})


def _model_keys_check(repo: Path, model: str | None) -> tuple[bool, str]:
    if model is None:
        return (True, "model keys: OK no model requested")
    try:
        data = _models_config(repo)
    except (OSError, ValueError, TypeError) as exc:
        return (False, f"model keys: FAIL cannot read models.json: {exc}")
    entry = next(
        (
            item
            for item in data.get("models", [])
            if isinstance(item, dict) and item.get("canonical") == model
        ),
        None,
    )
    if entry is None:
        return (False, f"model keys: FAIL {model} not in models.json")
    providers = {
        item["name"]: item
        for item in data.get("providers", [])
        if isinstance(item, dict) and "name" in item
    }
    names = list(entry.get("providers", {}))
    env_names = _model_key_env_names(data, model)
    states: list[str] = []
    for name in names:
        provider = providers.get(name)
        if provider is None:
            return (False, f"model keys: FAIL provider {name} unknown")
        for env_name in provider.get("keys_env", []):
            state = "set" if os.environ.get(env_name) else "unset"
            states.append(f"{env_name} {state}")
    if env_names and not any(os.environ.get(name) for name in env_names):
        message = (
            f"model keys: FAIL {model} via {', '.join(names)}: "
            f"set one of {', '.join(env_names)} ({', '.join(states)})"
        )
        return (False, message)
    return (
        True,
        f"model keys: OK {model} via {', '.join(names)} ({', '.join(states)})",
    )


def _model_key_env_names(data: dict[str, Any], model: str) -> list[str]:
    """The key env var names of every provider serving the model."""
    entry = next(
        (
            item
            for item in data.get("models", [])
            if isinstance(item, dict) and item.get("canonical") == model
        ),
        None,
    )
    if entry is None:
        return []
    providers = {
        item["name"]: item
        for item in data.get("providers", [])
        if isinstance(item, dict) and "name" in item
    }
    env_names: list[str] = []
    for name in entry.get("providers", {}):
        provider = providers.get(name)
        if provider is None:
            continue
        env_names.extend(provider.get("keys_env", []))
    return env_names


def _api_key_refusal(repo: Path, model: str) -> str | None:
    """Why the model has no resolvable API key, or None when it has one."""
    try:
        data = _models_config(repo)
    except (OSError, ValueError, TypeError):
        return None  # models.json problems are _run_refusal's report
    env_names = _model_key_env_names(data, model)
    if not env_names or any(os.environ.get(name) for name in env_names):
        return None
    return f"no API key for model {model!r}: set one of {', '.join(env_names)}"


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


def _git_check(repo: Path) -> tuple[bool, str]:
    commit, dirty = git_state(repo)
    state = "dirty" if dirty else "clean"
    return (True, f"git state: OK commit {commit[:7]} {state}")


def _budget_check(args: argparse.Namespace) -> tuple[bool, str]:
    used = runs_used(args.artifacts_dir / "ledger.jsonl")
    left = DEFAULT_CEILING - used
    return (
        True,
        f"budget: OK {used}/{DEFAULT_CEILING} used, {left} remaining",
    )


def _grader_check(
    grader: Grader | None,
    moulinette: Path | None,
    args: argparse.Namespace,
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


def _models_config(repo: Path) -> dict[str, Any]:
    path = repo / "models.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path} must hold a JSON object")
    return data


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


def _all_records(artifacts: Path) -> list[RunRecord]:
    records: list[RunRecord] = []
    if not artifacts.is_dir():
        return records
    for label_dir in sorted(artifacts.iterdir()):
        if label_dir.is_dir():
            records.extend(iter_records(artifacts, label_dir.name))
    return records


def _write_json(payload: dict[str, object], out: Path | None) -> None:
    if out is None:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _optional(value: object) -> str:
    return "-" if value is None else str(value)


def _parser() -> argparse.ArgumentParser:
    repo = repo_root()
    parser = argparse.ArgumentParser(
        prog="benchmarks.mbpp_bench",
        description="Run, record and report MBPP bench batches.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_run(sub, repo)
    _add_report(sub, repo)
    _add_compare(sub, repo)
    _add_sync(sub, repo)
    _add_ledger(sub, repo)
    _add_preflight(sub, repo)
    return parser


def _common(parser: argparse.ArgumentParser, repo: Path) -> None:
    parser.add_argument(
        "--moulinette-dir",
        type=Path,
        default=None,
        help="Grader dir (default: $MOULINETTE_DIR or ../moulinette)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=repo / "cache" / "mbpp_bench",
        help="Where run records and the ledger live",
    )
    parser.add_argument(
        "--devlog",
        type=Path,
        default=repo / "benchmarks" / "mbpp_devlog.md",
        help="The append-only devlog file",
    )


def _add_run(sub: _SubParsersAction, repo: Path) -> None:
    parser = sub.add_parser(
        "run", help="Run a batch of MBPP tasks and record every run"
    )
    _common(parser, repo)
    parser.add_argument("--label", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument(
        "--final-check", choices=("sandbox", "mcp"), default="sandbox"
    )
    parser.add_argument(
        "--agent-arg",
        action="append",
        default=None,
        metavar="A",
        help="Extra agent CLI flag, repeatable",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Models config read only for limits.mbpp.max_time_seconds, "
            "the agent kill timeout; the harness never forwards it to "
            "the agent, which reads the repository's models.json unless "
            "you pass --agent-arg --config=..."
        ),
    )
    parser.add_argument("--pause", type=float, default=3.0)
    parser.add_argument("--provider-cooldown", type=float, default=60.0)
    parser.add_argument("--max-total-runs", type=int, default=DEFAULT_CEILING)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--no-false-rejection-check", action="store_true")
    parser.set_defaults(func=_cmd_run)


def _add_report(sub: _SubParsersAction, repo: Path) -> None:
    parser = sub.add_parser("report", help="Summarize one label's records")
    _common(parser, repo)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.set_defaults(func=_cmd_report)


def _add_compare(sub: _SubParsersAction, repo: Path) -> None:
    parser = sub.add_parser("compare", help="Compare two labels")
    _common(parser, repo)
    parser.add_argument("--a", required=True, help="First label")
    parser.add_argument("--b", required=True, help="Second label")
    parser.add_argument("--out", type=Path, default=None)
    parser.set_defaults(func=_cmd_compare)


def _add_sync(sub: _SubParsersAction, repo: Path) -> None:
    parser = sub.add_parser(
        "sync", help="Append run records missing from the devlog"
    )
    _common(parser, repo)
    parser.set_defaults(func=_cmd_sync)


def _add_ledger(sub: _SubParsersAction, repo: Path) -> None:
    parser = sub.add_parser(
        "ledger", help="Show budget usage, optionally add a manual event"
    )
    _common(parser, repo)
    parser.add_argument("--add-manual", type=int, default=None)
    parser.add_argument("--note", default="")
    parser.add_argument("--max-total-runs", type=int, default=DEFAULT_CEILING)
    parser.set_defaults(func=_cmd_ledger)


def _add_preflight(sub: _SubParsersAction, repo: Path) -> None:
    parser = sub.add_parser(
        "preflight",
        help="Check grader, daemon, dataset, keys, CLI, git and budget",
    )
    _common(parser, repo)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skip-grader-check", action="store_true")
    parser.set_defaults(func=_cmd_preflight)


if __name__ == "__main__":
    sys.exit(main())
