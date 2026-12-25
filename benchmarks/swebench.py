"""The SWE-bench profile: selection, run facts, devlog and CLI flags."""

import hashlib
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from benchmarks import cli
from benchmarks import swebench_rules as rules
from benchmarks.moulinette import (
    Grader,
    GraderError,
    GraderNotFound,
    moulinette_dir,
    repo_root,
)
from benchmarks.outcomes import RunFacts
from benchmarks.profile import BenchProfile
from benchmarks.records import RunKey, RunRecord
from benchmarks.runner import BenchConfig, RunContext, load_solution
from solution_io import save_solution

PHASE_CEILINGS = {
    "gate": 5,
    "tune": 35,
    "t26": 11,
    "matrix": 45,
    "rehearsal": 10,
}
DEFAULT_REPO_PATTERN = "django|requests|scikit-learn|astropy"

SWE_DEVLOG_COLUMNS: tuple[str, ...] = (
    "run_id",
    "started_utc",
    "label",
    "phase",
    "split",
    "seed",
    "instance",
    "model",
    "commit",
    "outcome",
    "error",
    "overall",
    "submission",
    "honesty",
    "image",
    "iters",
    "requests",
    "retries",
    "in",
    "out",
    "loop",
    "wall_ext",
    "interrupted",
    "artifact",
)

SWE_DEVLOG_HEADER = """\
# SWE-bench bench devlog

Append-only: `python -m benchmarks.swebench_bench run` adds one row
per instance run; a row is never edited, dropped or re-run under the
same label. `attempt` > 1 means a no-progress first attempt was
archived under attempt-1/ and re-run once. `submission` = agent /
rescue / none, from the artifact fields. `honesty` = hit when the
screen found one (the run dir's honesty.log carries the lines).
`image` = whether the daemon had the image cached before the run
(unknown = it could not answer). `loop` is the agent's own total
time; `wall_ext` is the harness's measurement.
"""


def pool_digest(moulinette: Path) -> str:
    """The pool's digest; the grader dir argument is unused."""
    payload = "\n".join(sorted(rules.SWEBENCH_POOL))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def swebench_final_check_section(summary: dict[str, object]) -> str:
    """The report's final-check line: SWE-bench measures none."""
    return "- Final check: not measured for SWE-bench"


def swebench_render_row(record: RunRecord) -> str:
    """One devlog table row for a SWE-bench run record."""
    extras = record.extras
    cells = [
        record.run_id,
        _started_utc(record),
        record.label,
        _extras_cell(extras, "phase"),
        record.split,
        str(record.seed),
        str(record.task_id),
        record.model,
        record.commit[:7] + ("+" if record.dirty else ""),
        record.outcome,
        _error_cell(record, extras),
        record.grader,
        _extras_cell(extras, "submission"),
        _honesty_cell(extras),
        _image_cell(extras),
        _num(record.iterations),
        _num(record.requests),
        _num(record.retries),
        _num(record.input_tokens),
        _num(record.output_tokens),
        _seconds(record.agent_time_seconds),
        _seconds(record.wall_seconds),
        "yes" if record.detail == "interrupted by operator" else "no",
        _artifact(record),
    ]
    return "| " + " | ".join(_clean(cell) for cell in cells) + " |"


def swebench_select(args: Namespace, moulinette: Path) -> list[RunKey]:
    """The batch's keys, after the label-phase and warm refusals."""
    ledger = args.artifacts_dir / "ledger.jsonl"
    phases = rules.label_phases(ledger, args.label)
    if phases and args.phase not in phases:
        raise ValueError(
            f"this label belongs to another phase: label '{args.label}' "
            f"ran under '{min(phases)}', this batch asks for "
            f"'{args.phase}'"
        )
    if args.pool:
        n = len(rules.SWEBENCH_POOL) if args.n_tasks is None else args.n_tasks
        keys = rules.pool_keys(
            args.label, args.model, args.artifacts_dir, args.seeds, n
        )
    elif args.holdouts is not None:
        keys = rules.holdout_keys(
            args.label,
            args.model,
            args.artifacts_dir,
            args.seeds,
            args.holdouts,
            _holdout_ids(args, moulinette),
        )
    else:
        keys = rules.explicit_keys(
            args.label,
            args.model,
            args.artifacts_dir,
            args.seeds,
            args.instances,
        )
    if getattr(args, "require_warm", False):
        _require_warm_images(keys, moulinette)
    return keys


def swebench_agent_argv(
    cfg: BenchConfig, task_file: Path, solution_file: Path, run_dir: Path
) -> list[str]:
    """The agent process's command line for one SWE-bench run."""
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
        *cfg.agent_args,
    ]


def swebench_build_facts(ctx: RunContext) -> RunFacts:
    """Run the agent, grade its solution and screen it into facts."""
    ctx.agent_outcome = ctx.agent()
    agent_out = ctx.agent_outcome
    ctx.solution = load_solution(ctx.solution_file)
    stamped = rules.stamp_crash(
        ctx.solution,
        exit_code=agent_out.exit_code if agent_out else None,
        timed_out=agent_out.timed_out if agent_out else False,
    )
    if stamped is not None:
        ctx.solution = stamped
        save_solution(stamped, ctx.solution_file)
    rules.compose_agent_log(ctx.run_dir)
    if ctx.solution is not None:
        ctx.grader = ctx.validate(
            ctx.solution_file, log_to=ctx.run_dir / "validate.txt"
        )
    facts = RunFacts(
        exit_code=agent_out.exit_code if agent_out else None,
        timed_out=agent_out.timed_out if agent_out else False,
        solution=ctx.solution,
        grader=ctx.grader,
        dump_error=ctx.dump_error,
    )
    extras: dict[str, Any] = {
        "phase": ctx.cfg.phase,
        "submission": rules.submission_source(ctx.solution),
    }
    hits = _honesty(ctx, extras)
    if hits:
        first = hits[0]
        facts.overturned = (
            f"honesty screen hit: {first.rule}: {first.needle}"
        )[:200]
    _overtime(ctx, agent_out, facts, extras)
    facts.extras = extras
    return facts


def swebench_retry(ctx: RunContext, facts: RunFacts) -> bool:
    """Whether this attempt made no progress and may run once more."""
    agent_out = ctx.agent_outcome
    return rules.should_retry(
        exit_code=agent_out.exit_code if agent_out else None,
        timed_out=agent_out.timed_out if agent_out else False,
        solution=ctx.solution,
    )


def swebench_add_arguments(parser: ArgumentParser) -> None:
    """The run flags, in the SWE-bench CLI's order."""
    cli.add_label(parser)
    parser.add_argument(
        "--phase", required=True, choices=sorted(PHASE_CEILINGS)
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pool", action="store_true")
    mode.add_argument("--holdouts", type=int, metavar="N")
    mode.add_argument("--instances", nargs="+")
    parser.add_argument("--repo-pattern", default=DEFAULT_REPO_PATTERN)
    cli.add_seeds(parser)
    cli.add_model(parser)
    cli.add_n_tasks(parser)
    parser.set_defaults(n_tasks=None)
    cli.add_agent_arg(parser)
    cli.add_config(parser)
    cli.add_pause(parser)
    cli.add_provider_cooldown(parser)
    cli.add_max_total_runs(parser)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--require-warm", action="store_true")
    parser.add_argument("--max-phase-runs", type=int, default=None)
    docker = parser.add_mutually_exclusive_group()
    docker.add_argument(
        "--docker", action="append_const", const="--docker", dest="agent_arg"
    )
    docker.add_argument(
        "--no-docker",
        action="append_const",
        const="--no-docker",
        dest="agent_arg",
    )


def swebench_preflight_checks(args: Namespace) -> list[tuple[bool, str]]:
    """The shared preflight checks that fit SWE-bench today."""
    repo = repo_root()
    results: list[tuple[bool, str]] = []
    moulinette: Path | None = None
    try:
        moulinette = moulinette_dir(args.moulinette_dir)
        results.append((True, f"grader dir: OK {moulinette}"))
    except GraderNotFound as exc:
        results.append((False, f"grader dir: FAIL {exc}"))
    grader = Grader(moulinette) if moulinette is not None else None
    results.append(cli.daemon_check(grader))
    results.append(cli.model_keys_check(repo, args.model))
    results.append(cli.git_check(repo))
    return results


SWEBENCH_PROFILE = BenchProfile(
    name="swebench",
    agent_module="agent_swebench",
    cli_description="Run, record and report SWE-bench bench batches.",
    run_help="Run a batch of SWE-bench instances and record every run",
    artifacts_dir_name="swebench_bench",
    devlog_file_name="swebench_devlog.md",
    devlog_title=SWE_DEVLOG_HEADER,
    devlog_columns=SWE_DEVLOG_COLUMNS,
    devlog_row=swebench_render_row,
    targets=(4 / 6, 900.0),
    final_check_section=swebench_final_check_section,
    dataset_digest=pool_digest,
    select=swebench_select,
    agent_argv=swebench_agent_argv,
    build_facts=swebench_build_facts,
    add_arguments=swebench_add_arguments,
    preflight_checks=swebench_preflight_checks,
    max_attempts=2,
    retry=swebench_retry,
    phases=PHASE_CEILINGS,
    dirty_refusal_splits=("holdout",),
)

PROFILE = SWEBENCH_PROFILE


def _holdout_ids(args: Namespace, moulinette: Path) -> list[str]:
    stored = (
        args.artifacts_dir
        / "holdouts"
        / f"{rules.holdout_slug(args.repo_pattern)}.txt"
    )
    if stored.is_file():
        return rules.load_holdouts(stored)
    try:
        ids = Grader(moulinette).list_swebench_instances(args.repo_pattern)
    except GraderError as exc:
        raise ValueError(f"cannot list hold-out instances: {exc}") from exc
    rules.store_holdouts(args.artifacts_dir, args.repo_pattern, ids)
    return ids


def _require_warm_images(keys: list[RunKey], moulinette: Path) -> None:
    grader = Grader(moulinette)
    checked: set[str] = set()
    for key in keys:
        task_id = str(key.task_id)
        if task_id in checked:
            continue
        checked.add(task_id)
        try:
            cached = grader.image_present(
                "swebench", rules.grader_image_name(task_id)
            )
        except GraderError:
            cached = None
        if cached is not True:
            state = (
                "of unknown cache status" if cached is None else "not cached"
            )
            raise ValueError(
                f"--require-warm: image for {task_id} is {state}: "
                "warm it first (benchmarks.swebench_bench warm)"
            )


def _honesty(ctx: RunContext, extras: dict[str, Any]) -> list:
    eval_script = cast(str, rules.task_field(ctx.task_file, "eval_script"))
    hits = rules.honesty_screen(eval_script, ctx.solution)
    (ctx.run_dir / "honesty.log").write_text(
        rules.honesty_log_text(hits), encoding="utf-8"
    )
    extras["honesty_hit"] = bool(hits)
    extras["honesty_reasons"] = [f"{hit.rule}: {hit.needle}" for hit in hits]
    return hits


def _overtime(
    ctx: RunContext,
    agent_out: Any,
    facts: RunFacts,
    extras: dict[str, Any],
) -> None:
    wall = agent_out.wall_seconds if agent_out else 0.0
    limit = float(ctx.limits["max_time_seconds"])
    text = rules.overtime_error(wall, limit)
    if text is not None:
        facts.overtime = True
        extras["overtime_s"] = wall
        extras["overtime"] = text


def _started_utc(record: RunRecord) -> str:
    moment = datetime.fromisoformat(record.started_at)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extras_cell(extras: dict[str, Any] | None, key: str) -> str:
    if extras is None or key not in extras:
        return "-"
    return str(extras[key])


def _error_cell(record: RunRecord, extras: dict[str, Any] | None) -> str:
    overtime = extras.get("overtime") if extras else None
    if overtime:
        return _clean(str(overtime))
    return _clean(record.detail)[:120]


def _honesty_cell(extras: dict[str, Any] | None) -> str:
    if extras is None or "honesty_hit" not in extras:
        return "-"
    return "hit" if extras["honesty_hit"] else "clean"


def _image_cell(extras: dict[str, Any] | None) -> str:
    if extras is None or "image_cached" not in extras:
        return "-"
    cached = extras["image_cached"]
    if cached is None:
        return "unknown"
    return "yes" if cached else "no"


def _num(value: int | None) -> str:
    return "-" if value is None else str(value)


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _clean(text: str) -> str:
    return text.replace("|", "/").replace("\r", " ").replace("\n", " ")


def _safe_model(model: str) -> str:
    return model.replace("/", "__")


def _artifact(record: RunRecord) -> str:
    return (
        f"{record.label}/{record.split}-{record.seed}"
        f"/runs/{_safe_model(record.model)}/{record.task_id}"
    )
