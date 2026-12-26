"""Shared bench CLI plumbing: parser, verbs, refusals and checks."""

import argparse
import json
import os
import sys
from argparse import _SubParsersAction
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    read_limits,
    run_batch,
)

if TYPE_CHECKING:
    from benchmarks.profile import BenchProfile

DEFAULT_CEILING = 120


def agent_command_for(cfg: BenchConfig) -> AgentCommand:
    """The agent seam: returns the runner's real spawn command."""
    return cfg.agent_command()


def main(argv: list[str] | None, profile: "BenchProfile") -> int:
    """Parse argv, dispatch one subcommand, return the exit code."""
    args = build_parser(profile).parse_args(argv)
    try:
        return args.func(args, profile)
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


def retry_refusals(records: Sequence[RunRecord]) -> list[tuple[str, str]]:
    """(run_id, refusal message) of every record whose retry was refused."""
    pairs: list[tuple[str, str]] = []
    for record in records:
        message = (record.extras or {}).get("retry_refused")
        if message is not None:
            pairs.append((record.run_id, str(message)))
    return pairs


def _cmd_run(args: argparse.Namespace, profile: "BenchProfile") -> int:
    repo = repo_root()
    moulinette = moulinette_dir(args.moulinette_dir)
    try:
        keys = profile.select(args, moulinette)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        data = _models_config(repo)
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: cannot read models.json: {exc}", file=sys.stderr)
        return 2
    names = {
        str(item.get("canonical"))
        for item in data.get("models", [])
        if isinstance(item, dict)
    }
    if args.model not in names:
        message = f"model {args.model!r} not in models.json"
        print(f"error: {message}", file=sys.stderr)
        return 2
    key_refusal = _api_key_refusal(repo, args.model)
    if key_refusal is not None:
        print(f"error: {key_refusal}", file=sys.stderr)
        return 2
    config = args.config if args.config is not None else repo / "models.json"
    try:
        limits = read_limits(config, profile.name)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read the models config: {exc}", file=sys.stderr)
        return 2
    phase = getattr(args, "phase", None)
    phase_ceilings: dict[str, int] | None = None
    if phase is not None:
        phase_ceilings = dict(profile.phases or {})
        max_phase_runs = getattr(args, "max_phase_runs", None)
        if max_phase_runs is not None:
            phase_ceilings[phase] = max_phase_runs
    cfg = BenchConfig(
        repo_root=repo,
        artifacts_dir=args.artifacts_dir,
        devlog_path=args.devlog,
        moulinette=moulinette,
        label=args.label,
        split=getattr(args, "split", ""),
        model=args.model,
        final_check=getattr(args, "final_check", "sandbox"),
        agent_args=list(args.agent_arg or []),
        agent_timeout_s=float(limits["max_time_seconds"]) + TIMEOUT_MARGIN_S,
        pause_s=args.pause,
        provider_cooldown_s=args.provider_cooldown,
        max_total_runs=args.max_total_runs,
        check_false_rejections=not getattr(
            args, "no_false_rejection_check", False
        ),
        allow_dirty=args.allow_dirty,
        benchmark=profile.name,
        agent_module=profile.agent_module,
        phase=phase,
        phase_ceilings=phase_ceilings,
    )
    grader = Grader(moulinette)
    agent = agent_command_for(cfg)
    result = run_batch(
        cfg,
        keys,
        grader=grader,
        agent=agent,
        git_state_fn=git_state,
        limits=limits,
        on_record=lambda record: print(_run_line(record), flush=True),
    )
    for run_id, message in retry_refusals(result.records):
        print(f"warning: {run_id}: {message}", file=sys.stderr)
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


def _run_line(record: RunRecord) -> str:
    return (
        f"{record.run_id} {record.outcome} "
        f"wall={record.wall_seconds:.1f}s "
        f"in={_optional(record.input_tokens)}/"
        f"out={_optional(record.output_tokens)} "
        f"req={_optional(record.requests)}"
    )


def _cmd_report(args: argparse.Namespace, profile: "BenchProfile") -> int:
    summary = summarize(
        iter_records(args.artifacts_dir, args.label), targets=profile.targets
    )
    summary["label"] = args.label
    section = profile.final_check_section
    print(render_summary(summary, final_check_section=section))
    _write_json(summary, args.out)
    return 0


def _cmd_compare(args: argparse.Namespace, profile: "BenchProfile") -> int:
    comparison = compare(
        iter_records(args.artifacts_dir, args.a),
        iter_records(args.artifacts_dir, args.b),
    )
    comparison["label_a"] = args.a
    comparison["label_b"] = args.b
    print(render_comparison(comparison))
    _write_json(comparison, args.out)
    return 0


def _cmd_sync(args: argparse.Namespace, profile: "BenchProfile") -> int:
    records = _all_records(args.artifacts_dir)
    missing = rows_missing_from_devlog(args.devlog, records)
    append_devlog_rows(
        args.devlog,
        missing,
        title=profile.devlog_title,
        columns=profile.devlog_columns,
        row=profile.devlog_row,
    )
    print(f"sync: {len(missing)} devlog rows appended")
    return 0


def _manual_event(args: argparse.Namespace) -> dict[str, object]:
    event: dict[str, object] = {
        "event": "manual",
        "n": args.add_manual,
        "note": args.note,
    }
    phase = getattr(args, "phase", None)
    if phase is not None:
        event["phase"] = phase
    return event


def _phase_lines(
    ledger: Path, args: argparse.Namespace, profile: "BenchProfile"
) -> None:
    phases = profile.phases
    if phases is None:
        return
    for name in sorted(phases):
        ceiling = phases[name]
        if name == getattr(args, "phase", None):
            requested = getattr(args, "max_phase_runs", None)
            if requested is not None:
                ceiling = requested
        used = runs_used(ledger, phase=name)
        print(
            f"phase {name}: {used}/{ceiling} used, {ceiling - used} remaining"
        )


def _cmd_ledger(args: argparse.Namespace, profile: "BenchProfile") -> int:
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
            append_event(ledger, _manual_event(args))
    used = runs_used(ledger)
    left = args.max_total_runs - used
    print(f"ledger: {used}/{args.max_total_runs} used, {left} remaining")
    _phase_lines(ledger, args, profile)
    return 0


def _cmd_preflight(args: argparse.Namespace, profile: "BenchProfile") -> int:
    results = profile.preflight_checks(args)
    for _, line in results:
        print(line)
    return 0 if all(ok for ok, _ in results) else 1


def daemon_check(grader: Grader | None) -> tuple[bool, str]:
    host = os.environ.get("DOCKER_HOST") or default_docker_host() or "unset"
    if grader is None:
        return (False, "docker daemon: FAIL no grader dir")
    try:
        grader.ping()
    except GraderError as exc:
        return (False, f"docker daemon: FAIL DOCKER_HOST={host}: {exc}")
    return (True, f"docker daemon: OK DOCKER_HOST={host}")


def model_keys_check(repo: Path, model: str | None) -> tuple[bool, str]:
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


def git_check(repo: Path) -> tuple[bool, str]:
    commit, dirty = git_state(repo)
    state = "dirty" if dirty else "clean"
    return (True, f"git state: OK commit {commit[:7]} {state}")


def budget_check(args: argparse.Namespace) -> tuple[bool, str]:
    used = runs_used(args.artifacts_dir / "ledger.jsonl")
    left = DEFAULT_CEILING - used
    return (
        True,
        f"budget: OK {used}/{DEFAULT_CEILING} used, {left} remaining",
    )


def _models_config(repo: Path) -> dict[str, Any]:
    path = repo / "models.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path} must hold a JSON object")
    return data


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
        return None  # models.json problems are the run refusal's report
    env_names = _model_key_env_names(data, model)
    if not env_names or any(os.environ.get(name) for name in env_names):
        return None
    return f"no API key for model {model!r}: set one of {', '.join(env_names)}"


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


def build_parser(profile: "BenchProfile") -> argparse.ArgumentParser:
    repo = repo_root()
    parser = argparse.ArgumentParser(
        prog=f"benchmarks.{profile.name}_bench",
        description=profile.cli_description,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_run(sub, repo, profile)
    _add_report(sub, repo, profile)
    _add_compare(sub, repo, profile)
    _add_sync(sub, repo, profile)
    _add_ledger(sub, repo, profile)
    _add_preflight(sub, repo, profile)
    profile.add_verbs(sub)
    return parser


def add_label(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--label", required=True)


def add_seeds(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=int, nargs="+", required=True)


def add_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)


def add_n_tasks(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n-tasks", type=int, default=20)


def add_agent_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent-arg",
        action="append",
        default=None,
        metavar="A",
        help="Extra agent CLI flag, repeatable",
    )


def add_config(parser: argparse.ArgumentParser) -> None:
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


def add_pause(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pause", type=float, default=3.0)


def add_provider_cooldown(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider-cooldown", type=float, default=60.0)


def add_max_total_runs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-total-runs", type=int, default=DEFAULT_CEILING)


def _common(
    parser: argparse.ArgumentParser, repo: Path, profile: "BenchProfile"
) -> None:
    parser.add_argument(
        "--moulinette-dir",
        type=Path,
        default=None,
        help="Grader dir (default: $MOULINETTE_DIR or ../moulinette)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=repo / "cache" / profile.artifacts_dir_name,
        help="Where run records and the ledger live",
    )
    parser.add_argument(
        "--devlog",
        type=Path,
        default=repo / "benchmarks" / profile.devlog_file_name,
        help="The append-only devlog file",
    )


def _add_run(
    sub: _SubParsersAction, repo: Path, profile: "BenchProfile"
) -> None:
    parser = sub.add_parser("run", help=profile.run_help)
    _common(parser, repo, profile)
    profile.add_arguments(parser)
    parser.set_defaults(func=_cmd_run)


def _add_report(
    sub: _SubParsersAction, repo: Path, profile: "BenchProfile"
) -> None:
    parser = sub.add_parser("report", help="Summarize one label's records")
    _common(parser, repo, profile)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.set_defaults(func=_cmd_report)


def _add_compare(
    sub: _SubParsersAction, repo: Path, profile: "BenchProfile"
) -> None:
    parser = sub.add_parser("compare", help="Compare two labels")
    _common(parser, repo, profile)
    parser.add_argument("--a", required=True, help="First label")
    parser.add_argument("--b", required=True, help="Second label")
    parser.add_argument("--out", type=Path, default=None)
    parser.set_defaults(func=_cmd_compare)


def _add_sync(
    sub: _SubParsersAction, repo: Path, profile: "BenchProfile"
) -> None:
    parser = sub.add_parser(
        "sync", help="Append run records missing from the devlog"
    )
    _common(parser, repo, profile)
    parser.set_defaults(func=_cmd_sync)


def _add_ledger(
    sub: _SubParsersAction, repo: Path, profile: "BenchProfile"
) -> None:
    parser = sub.add_parser(
        "ledger", help="Show budget usage, optionally add a manual event"
    )
    _common(parser, repo, profile)
    parser.add_argument("--add-manual", type=int, default=None)
    parser.add_argument("--note", default="")
    parser.add_argument("--max-total-runs", type=int, default=DEFAULT_CEILING)
    if profile.phases is not None:
        parser.add_argument(
            "--phase", choices=sorted(profile.phases), default=None
        )
        parser.add_argument("--max-phase-runs", type=int, default=None)
    parser.set_defaults(func=_cmd_ledger)


def _add_preflight(
    sub: _SubParsersAction, repo: Path, profile: "BenchProfile"
) -> None:
    parser = sub.add_parser(
        "preflight",
        help="Check grader, daemon, dataset, keys, CLI, git and budget",
    )
    _common(parser, repo, profile)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skip-grader-check", action="store_true")
    parser.set_defaults(func=_cmd_preflight)
