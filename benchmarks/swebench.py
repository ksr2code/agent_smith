"""The SWE-bench profile: selection, run facts, devlog and CLI flags."""

import hashlib
import json
import subprocess
import sys
import time
from argparse import ArgumentParser, Namespace, _SubParsersAction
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
from benchmarks.records import RunKey, RunRecord, runs_used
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

_disk_free_bytes = rules.disk_free_bytes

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
same label. An `attempt` greater than 1 in the run's record means a
no-progress first attempt was archived under attempt-1/ and re-run
once. `submission` = agent / rescue / none, from the artifact
fields. `honesty` = hit when the screen found one (the run dir's
honesty.log carries the lines). `image` = whether the daemon had
the image cached before the run (unknown = it could not answer).
`loop` is the agent's own total time; `wall_ext` is the harness's
measurement.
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
    grader = Grader(ctx.cfg.moulinette)
    try:
        cached = grader.image_present(
            ctx.cfg.benchmark,
            cast(str, rules.task_field(ctx.task_file, "docker_image")),
        )
    except GraderError:
        cached = None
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
    extras["image_cached"] = cached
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
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Models config read only for limits.swebench.max_time_seconds, "
            "the agent kill timeout; the harness never forwards it to "
            "the agent"
        ),
    )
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
    """Every SWE-bench preflight check, in the CLI's documented order."""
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
    results.append(_pool_dump_check(grader, args))
    results.append(cli.model_keys_check(repo, args.model))
    results.append(_agent_cli_check(repo))
    results.append(cli.git_check(repo))
    results.append(_budget_check(args))
    results.append(_image_name_check(args))
    results.append(_grader_check(grader, args))
    return results


def agent_cli_help(repo: Path) -> tuple[int, str]:
    """Exit code and text of `python -m agent_swebench --help`."""
    proc = subprocess.run(
        [sys.executable, "-m", "agent_swebench", "--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def _pool_dump_check(
    grader: Grader | None, args: Namespace
) -> tuple[bool, str]:
    if grader is None:
        return (False, "dataset: FAIL no grader dir")
    task_file = args.artifacts_dir / "preflight" / "task.json"
    task_file.unlink(missing_ok=True)
    try:
        grader.dump("swebench", rules.SWEBENCH_POOL[0], task_file)
    except (GraderError, OSError) as exc:
        return (False, f"dataset: FAIL {exc}")
    return (True, f"dataset: OK dumped {rules.SWEBENCH_POOL[0]}")


def _agent_cli_check(repo: Path) -> tuple[bool, str]:
    code, text = agent_cli_help(repo)
    if code == 0 and "--docker" in text:
        return (True, "agent cli: OK --help exits 0, lists --docker")
    if code == 0:
        return (False, "agent cli: FAIL --help lists no --docker")
    return (
        False,
        f"agent cli: FAIL python -m agent_swebench --help exits {code}",
    )


def _budget_check(args: Namespace) -> tuple[bool, str]:
    ledger = args.artifacts_dir / "ledger.jsonl"
    parts = [
        f"{phase} {runs_used(ledger, phase)}/{ceiling}"
        for phase, ceiling in PHASE_CEILINGS.items()
    ]
    return (True, "budget: OK " + ", ".join(parts))


def _image_name_check(args: Namespace) -> tuple[bool, str]:
    task_file = args.artifacts_dir / "preflight" / "task.json"
    if not task_file.is_file():
        return (False, "image names: FAIL no dumped task file")
    try:
        image = str(rules.task_field(task_file, "docker_image"))
        instance_id = str(rules.task_field(task_file, "instance_id"))
    except (OSError, ValueError, KeyError) as exc:
        return (False, f"image names: FAIL {exc}")
    grader_image = rules.grader_image_name(instance_id)
    if image != grader_image:
        return (
            False,
            (
                f"image names: FAIL task file has {image}, "
                f"grader computes {grader_image}"
            ),
        )
    return (True, "image names: OK task file matches the grader name")


def _grader_check(grader: Grader | None, args: Namespace) -> tuple[bool, str]:
    if args.skip_grader_check:
        return (True, "grader check: OK skipped")
    if grader is None:
        return (False, "grader check: FAIL no grader dir")
    task_file = args.artifacts_dir / "preflight" / "task.json"
    if not task_file.is_file():
        return (False, "grader check: FAIL no dumped task file")
    solution_file = task_file.parent / "solution.json"
    try:
        task_id = str(rules.task_field(task_file, "instance_id"))
        solution_file.write_text(
            json.dumps(_dummy_solution(task_id)), encoding="utf-8"
        )
        verdict = grader.validate("swebench", task_file, solution_file)
    except (GraderError, OSError, ValueError, KeyError) as exc:
        return (False, f"grader check: FAIL {exc}")
    if verdict.overall is False and (
        "Solution doesn't look like a git patch" in verdict.output
    ):
        return (
            True,
            "grader check: OK grader alive: rejected a non-patch solution",
        )
    if verdict.overall is None:
        return (False, "grader check: FAIL no Overall line in the output")
    return (False, "grader check: FAIL unexpected grader verdict")


def _dummy_solution(task_id: str) -> dict[str, object]:
    return {
        "task_id": task_id,
        "benchmark": "swebench",
        "success": True,
        "solution": "this is not a patch",
        "iterations": 1,
        "total_requests": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time_seconds": 0.0,
        "error": None,
    }


def _presence(grader: Grader, image: str) -> bool | None:
    """The daemon's answer for one image, or None when it cannot."""
    try:
        return grader.image_present("swebench", image)
    except GraderError:
        return None


def _free_gb(path: Path) -> float:
    """The free space on the path's filesystem, in GB."""
    return rules.disk_free_bytes(path) / 1024**3


def _warm_ids(args: Namespace, moulinette: Path) -> list[str]:
    """The warm selection: explicit ids, hold-outs, or the pool."""
    if args.instances:
        return list(dict.fromkeys(args.instances))
    if args.holdouts:
        return _holdout_ids(args, moulinette)
    return list(rules.SWEBENCH_POOL)


def _warm_dump_images(
    grader: Grader, artifacts: Path, ids: list[str]
) -> dict[str, str]:
    """Dump each id's task once; map the id to its task-file image."""
    images: dict[str, str] = {}
    for instance_id in ids:
        path = artifacts / "warm" / f"task-{instance_id}.json"
        grader.dump("swebench", instance_id, path)
        try:
            image = rules.task_field(path, "docker_image")
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(
                f"task file for {instance_id} has no docker_image: {exc}"
            ) from exc
        images[instance_id] = cast(str, image)
    return images


def _warm(args: Namespace) -> int:
    """The warm flow: dump, check disk, pull, verify, record."""
    moulinette = moulinette_dir(args.moulinette_dir)
    grader = Grader(moulinette)
    ids = _warm_ids(args, moulinette)
    started = time.monotonic()
    images = _warm_dump_images(grader, args.artifacts_dir, ids)
    presence = {
        instance_id: _presence(grader, image)
        for instance_id, image in images.items()
    }
    to_pull = rules.warm_plan(ids, presence)
    refusal = rules.disk_refusal(
        moulinette,
        len(to_pull),
        args.min_free_gb_per_image,
        free_fn=_disk_free_bytes,
    )
    if refusal is not None:
        raise ValueError(refusal)
    free_before = _free_gb(moulinette)
    errors: dict[str, str] = {}
    for instance_id in to_pull:
        try:
            grader.pull_image(images[instance_id])
        except GraderError as exc:
            errors[instance_id] = str(exc)
    free_after = _free_gb(moulinette)
    elapsed = time.monotonic() - started
    rows: list[dict[str, object]] = []
    for instance_id in ids:
        image = images[instance_id]
        grader_image = rules.grader_image_name(instance_id)
        rows.append(
            {
                "instance_id": instance_id,
                "image": image,
                "grader_image": grader_image,
                "names_match": image == grader_image,
                "present": _presence(grader, image),
                "pulled": (
                    instance_id in to_pull and instance_id not in errors
                ),
                "error": errors.get(instance_id),
            }
        )
    cli._write_json(
        {
            "free_gb_before": free_before,
            "free_gb_after": free_after,
            "elapsed_s": elapsed,
            "images": rows,
        },
        args.artifacts_dir / "warm.json",
    )
    for row in rows:
        state = "OK" if row["present"] is True else "FAIL"
        print(f"warm {row['instance_id']}: {row['image']} {state}")
    for row in rows:
        if row["names_match"] is False:
            print(
                f"image names: FAIL task file has {row['image']}, "
                f"grader computes {row['grader_image']}"
            )
    present = sum(1 for row in rows if row["present"] is True)
    print(f"warm: {present}/{len(rows)} images present")
    failed = (
        present < len(rows)
        or any(row["names_match"] is False for row in rows)
        or any(row["error"] is not None for row in rows)
    )
    return 1 if failed else 0


def _cmd_warm(args: Namespace, profile: BenchProfile) -> int:
    """Warm the selected images; report cache status and name checks."""
    try:
        return _warm(args)
    except (ValueError, GraderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _add_warm(sub: _SubParsersAction) -> None:
    """The warm verb: mode selection, repo pattern and the disk budget."""
    parser = sub.add_parser(
        "warm", help="Pre-pull the selected SWE-bench images"
    )
    cli._common(parser, repo_root(), SWEBENCH_PROFILE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pool", action="store_true")
    mode.add_argument("--holdouts", action="store_true")
    mode.add_argument("--instances", nargs="+")
    parser.add_argument("--repo-pattern", default=DEFAULT_REPO_PATTERN)
    parser.add_argument("--min-free-gb-per-image", type=float, default=5.0)
    parser.set_defaults(func=_cmd_warm)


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
    add_verbs=_add_warm,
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
    try:
        eval_script = cast(str, rules.task_field(ctx.task_file, "eval_script"))
    except (OSError, ValueError, KeyError) as exc:
        hits: list[rules.ScreenHit] = rules.unreadable_script_hits(exc)
    else:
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
