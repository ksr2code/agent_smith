"""Run one benchmark task end to end, or a batch of them, and record it."""

import contextlib
import json
import os
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.moulinette import Grader, GraderError, GraderVerdict
from benchmarks.outcomes import RunFacts, classify
from benchmarks.profile import BenchProfile, profile_for
from benchmarks.records import (
    RunKey,
    RunRecord,
    append_devlog_rows,
    append_event,
    batch_lock,
    iter_records,
    runs_used,
    write_record,
)
from benchmarks.splits import sample_keys, split_ids
from models import SolutionOutput

KILL_GRACE_S = 10.0
TIMEOUT_MARGIN_S = 30.0


class BudgetExceeded(RuntimeError):
    """The planned batch would overspend the owner's task-run ceiling."""


class DirtyTree(RuntimeError):
    """The official split may not be measured on a dirty tree."""


@dataclass
class AgentOutcome:
    """How the agent process ended, and how long it took."""

    exit_code: int | None
    timed_out: bool
    wall_seconds: float


AgentCommand = Callable[[RunKey, Path, Path, Path], AgentOutcome]


@dataclass
class BenchConfig:
    """Where and how a batch runs: paths, label, arm, pacing, ceiling."""

    repo_root: Path
    artifacts_dir: Path
    devlog_path: Path
    moulinette: Path
    label: str
    split: str
    model: str
    final_check: str = "sandbox"
    agent_args: list[str] = field(default_factory=list)
    agent_timeout_s: float = 150.0
    pause_s: float = 3.0
    provider_cooldown_s: float = 60.0
    max_total_runs: int = 120
    check_false_rejections: bool = True
    allow_dirty: bool = False
    benchmark: str = "mbpp"
    agent_module: str = "agent_mbpp"

    @property
    def ledger_path(self) -> Path:
        return self.artifacts_dir / "ledger.jsonl"

    @property
    def label_dir(self) -> Path:
        return self.artifacts_dir / self.label

    def agent_argv(
        self, task_file: Path, solution_file: Path, run_dir: Path
    ) -> list[str]:
        return profile_for(self.benchmark).agent_argv(
            self, task_file, solution_file, run_dir
        )

    def agent_command(self) -> AgentCommand:
        def run(
            key: RunKey, task_file: Path, solution_file: Path, run_dir: Path
        ) -> AgentOutcome:
            return spawn_agent(
                self.agent_argv(task_file, solution_file, run_dir),
                cwd=self.repo_root,
                env=None,
                timeout=self.agent_timeout_s,
                run_dir=run_dir,
            )

        return run


@dataclass
class BatchResult:
    records: list[RunRecord]
    exit_code: int


@dataclass
class RunContext:
    """One run's inputs and state, filled in by the profile's build_facts."""

    cfg: BenchConfig
    key: RunKey
    run_dir: Path
    task_file: Path
    solution_file: Path
    limits: dict[str, float]
    commit: str
    dirty: bool
    agent: Callable[[], AgentOutcome]
    validate: Callable[..., GraderVerdict]
    dump_error: str | None = None
    dataset_digest: str = ""
    agent_outcome: AgentOutcome | None = None
    solution: SolutionOutput | None = None
    grader: GraderVerdict | None = None
    sidecar: dict[str, Any] | None = None
    false_rejections: int | None = None
    false_rejection_unknown: int = 0


def spawn_agent(
    argv: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None,
    timeout: float,
    run_dir: Path,
) -> AgentOutcome:
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (
        (run_dir / "stdout.log").open("w", encoding="utf-8") as out,
        (run_dir / "stderr.log").open("w", encoding="utf-8") as err,
    ):
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        exit_code: int | None = None
        try:
            exit_code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return AgentOutcome(None, True, time.monotonic() - started)
        except KeyboardInterrupt:
            _kill_group(proc)
            raise
    return AgentOutcome(exit_code, False, time.monotonic() - started)


def _kill_group(proc: subprocess.Popen[Any]) -> None:
    """SIGTERM the group, grace-wait, then SIGKILL whatever is left."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(KeyboardInterrupt, subprocess.TimeoutExpired):
        proc.wait(timeout=KILL_GRACE_S)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(KeyboardInterrupt):
        proc.wait()


def read_limits(config_path: Path, benchmark: str) -> dict[str, float]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        return data["limits"][benchmark]
    except KeyError:
        raise ValueError(
            f"{config_path}: no limits for '{benchmark}'"
        ) from None


def git_state(repo_root: Path) -> tuple[str, bool]:
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ("unknown", True)
    return (head.stdout.strip(), status.stdout.strip() != "")


def plan_batch(
    cfg: BenchConfig, seeds: Sequence[int], n_tasks: int
) -> list[RunKey]:
    pool = split_ids(cfg.moulinette, cfg.split)
    return sample_keys(
        pool,
        cfg.label,
        cfg.split,
        cfg.model,
        cfg.artifacts_dir,
        seeds,
        n_tasks,
    )


def _classify(facts: RunFacts) -> tuple[str, str]:
    """Classify facts, or record infra when the classification fails."""
    try:
        return classify(facts)
    except Exception as exc:  # noqa: BLE001 — a run never aborts the batch
        return "infra", _harness_detail(exc)


def run_one(
    cfg: BenchConfig,
    key: RunKey,
    *,
    grader: Grader,
    agent: AgentCommand,
    commit: str,
    dirty: bool,
    limits: dict[str, float] | None = None,
) -> RunRecord:
    run_dir = key.dir_under(cfg.artifacts_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    profile = profile_for(cfg.benchmark)
    task_file = run_dir / "task.json"
    solution_file = run_dir / "solution.json"

    def call_agent() -> AgentOutcome:
        return agent(key, task_file, solution_file, run_dir)

    def call_validate(
        solution: Path,
        *,
        skip_metrics: bool = False,
        log_to: Path | None = None,
    ) -> GraderVerdict:
        return grader.validate(
            cfg.benchmark,
            task_file,
            solution,
            skip_metrics=skip_metrics,
            log_to=log_to,
        )

    ctx = RunContext(
        cfg=cfg,
        key=key,
        run_dir=run_dir,
        task_file=task_file,
        solution_file=solution_file,
        limits=limits if limits is not None else {},
        commit=commit,
        dirty=dirty,
        agent=call_agent,
        validate=call_validate,
    )
    facts: RunFacts | None = None
    interrupted = False
    outcome, detail = "", ""
    dump_ok = False
    try:
        _dump_task(ctx, grader, profile)
        dump_ok = ctx.dump_error is None
        if not dump_ok:
            facts = RunFacts(
                exit_code=None,
                timed_out=False,
                solution=None,
                grader=None,
                dump_error=ctx.dump_error,
            )
            outcome, detail = _classify(facts)
    except KeyboardInterrupt:
        interrupted = True
        facts = _interrupt_facts(ctx)
        outcome, detail = _classify(facts)
    except Exception as exc:  # noqa: BLE001 — a run never aborts the batch
        outcome, detail = "infra", _harness_detail(exc)
    if dump_ok:
        # the ledger start is persistence: an unwritable ledger must stop
        # the batch before any run is spent
        append_event(cfg.ledger_path, _start_event(key))
        try:
            facts = profile.build_facts(ctx)
            outcome, detail = _classify(facts)
        except KeyboardInterrupt:
            interrupted = True
            facts = _interrupt_facts(ctx)
            outcome, detail = _classify(facts)
        except Exception as exc:  # noqa: BLE001 — a run never aborts the batch
            facts = None
            outcome, detail = "infra", _harness_detail(exc)
    record = _build_record(
        cfg, key, commit, dirty, started_at, ctx, facts, outcome, detail
    )
    write_record(record, run_dir / "result.json")
    append_event(cfg.ledger_path, _finish_event(key, record))
    append_devlog_rows(
        cfg.devlog_path,
        [record],
        title=profile.devlog_title,
        columns=profile.devlog_columns,
        row=profile.devlog_row,
    )
    if interrupted:
        raise KeyboardInterrupt
    return record


def _dump_task(ctx: RunContext, grader: Grader, profile: BenchProfile) -> None:
    ctx.dataset_digest = profile.dataset_digest(ctx.cfg.moulinette)
    try:
        grader.dump(
            ctx.cfg.benchmark, ctx.key.task_id, ctx.run_dir / "task.json"
        )
    except GraderError as exc:
        ctx.dump_error = str(exc)


def _interrupt_facts(ctx: RunContext) -> RunFacts:
    agent_out = ctx.agent_outcome
    return RunFacts(
        exit_code=agent_out.exit_code if agent_out else None,
        timed_out=agent_out.timed_out if agent_out else False,
        solution=ctx.solution,
        grader=ctx.grader,
        dump_error=ctx.dump_error,
        interrupted=True,
    )


def _harness_detail(exc: Exception) -> str:
    return f"harness error: {type(exc).__name__}: {exc}"[:200]


def _build_record(
    cfg: BenchConfig,
    key: RunKey,
    commit: str,
    dirty: bool,
    started_at: str,
    ctx: RunContext,
    facts: RunFacts | None,
    outcome: str,
    detail: str,
) -> RunRecord:
    agent_out = ctx.agent_outcome
    sidecar = ctx.sidecar
    solution = ctx.solution
    verdict = ctx.grader
    return RunRecord(
        label=key.label,
        split=key.split,
        seed=key.seed,
        task_id=key.task_id,
        model=key.model,
        final_check=sidecar["arm"] if sidecar else cfg.final_check,
        commit=commit,
        dirty=dirty,
        started_at=started_at,
        finished_at=_utc_now(),
        outcome=outcome,
        detail=detail,
        grader=_grader_str(verdict),
        grader_correctness=verdict.correctness if verdict else None,
        grader_metrics_valid=verdict.metrics_valid if verdict else None,
        grader_errors=list(verdict.errors) if verdict else [],
        claimed=solution.success if solution else None,
        agent_error=solution.error if solution else None,
        iterations=solution.iterations if solution else None,
        requests=solution.total_requests if solution else None,
        input_tokens=solution.total_input_tokens if solution else None,
        output_tokens=solution.total_output_tokens if solution else None,
        retries=sum(step.retries for step in solution.steps)
        if solution
        else None,
        agent_time_seconds=solution.total_time_seconds if solution else None,
        wall_seconds=agent_out.wall_seconds if agent_out else 0.0,
        exit_code=agent_out.exit_code if agent_out else None,
        timed_out=agent_out.timed_out if agent_out else False,
        final_checks=int(sidecar["checks"]) if sidecar else None,
        final_rejections=int(sidecar["rejections"]) if sidecar else 0,
        final_infra_failures=int(sidecar["infra_failures"]) if sidecar else 0,
        final_check_ms=[int(ms) for ms in sidecar["durations_ms"]]
        if sidecar
        else [],
        false_rejections=ctx.false_rejections,
        false_rejection_unknown=ctx.false_rejection_unknown,
        agent_args=list(cfg.agent_args),
        dataset_digest=ctx.dataset_digest,
        extras=facts.extras if facts is not None else None,
    )


def _grader_str(verdict: GraderVerdict | None) -> str:
    if verdict is None:
        return "NONE"
    if verdict.overall is None:
        return "ERROR"
    return "PASSED" if verdict.overall else "FAILED"


def _start_event(key: RunKey) -> dict[str, object]:
    return {"event": "start", "run_id": key.run_id, "ts": _utc_now()}


def _finish_event(key: RunKey, record: RunRecord) -> dict[str, object]:
    return {
        "event": "finish",
        "run_id": key.run_id,
        "outcome": record.outcome,
        "ts": record.finished_at,
    }


def run_batch(
    cfg: BenchConfig,
    keys: Sequence[RunKey],
    *,
    grader: Grader,
    agent: AgentCommand,
    sleep: Callable[[float], None] = time.sleep,
    git_state_fn: Callable[[Path], tuple[str, bool]] = git_state,
    on_record: Callable[[RunRecord], None] | None = None,
    limits: dict[str, float] | None = None,
) -> BatchResult:
    """Run the unrecorded keys under the artifacts directory's lock."""
    with batch_lock(cfg.ledger_path.parent):
        pending = [
            key
            for key in keys
            if not (key.dir_under(cfg.artifacts_dir) / "result.json").is_file()
        ]
        used = runs_used(cfg.ledger_path)
        if used + len(pending) > cfg.max_total_runs:
            raise BudgetExceeded(
                f"budget exceeded: {used} used + {len(pending)} planned > "
                f"{cfg.max_total_runs} max "
                f"(remaining {cfg.max_total_runs - used})"
            )
        commit, dirty = git_state_fn(cfg.repo_root)
        if dirty and cfg.split == "test" and not cfg.allow_dirty:
            raise DirtyTree(f"test split refused on a dirty tree at {commit}")
        records: list[RunRecord] = []
        for index, key in enumerate(pending):
            # a duplicate in the plan, or a concurrent batch, may have
            # finished this key while earlier runs of this batch were going
            if (key.dir_under(cfg.artifacts_dir) / "result.json").is_file():
                continue
            record = run_one(
                cfg,
                key,
                grader=grader,
                agent=agent,
                commit=commit,
                dirty=dirty,
                limits=limits,
            )
            records.append(record)
            if on_record is not None:
                on_record(record)
            if index + 1 < len(pending):
                pause = (
                    cfg.provider_cooldown_s
                    if record.outcome == "provider"
                    else cfg.pause_s
                )
                sleep(pause)
    passed = all(record.outcome == "pass" for record in records)
    return BatchResult(records, 0 if passed else 1)


def arm_mismatches(cfg: BenchConfig) -> dict[str, int]:
    """The label's completed runs measured with another final check."""
    mismatches: dict[str, int] = {}
    for record in iter_records(cfg.artifacts_dir, cfg.label):
        if record.final_check != cfg.final_check:
            mismatches[record.final_check] = (
                mismatches.get(record.final_check, 0) + 1
            )
    return mismatches


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
