"""Run records, the budget ledger and the append-only devlog."""

import dataclasses
import errno
import fcntl
import json
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEVLOG_COLUMNS = (
    "run_id",
    "started_utc",
    "label",
    "split",
    "seed",
    "task",
    "model",
    "check",
    "commit",
    "outcome",
    "detail",
    "grader",
    "claimed",
    "iters",
    "requests",
    "retries",
    "in",
    "out",
    "agent_s",
    "wall_s",
    "fc",
    "recovered",
    "false_rej",
    "artifact",
)

DEVLOG_HEADER = """\
# MBPP bench devlog

Append-only: `python -m benchmarks.mbpp_bench run` adds one row per task
run; a row is never edited, dropped or re-run under the same label. Each
row is backed by the artifact directory named in its last column (under
the bench cache, not committed). `fc` = final checks/rejections/
infrastructure failures (`-` when the run kept no final-check log);
`recovered` = a rejected answer was followed by an accepted one;
`false_rej` = rejected answers the grader would have accepted (`(N
unknown)` = rechecks the grader could not decide);
`grader` = the moulinette's `Overall` line (PASSED/FAILED; ERROR = it
crashed, NONE = not run).
"""


@dataclasses.dataclass(frozen=True)
class RunKey:
    """One benchmark run's identity: (label, split, seed, task, model)."""

    label: str
    split: str
    seed: int
    task_id: int | str
    model: str

    @property
    def run_id(self) -> str:
        return _run_id(
            self.label, self.split, self.seed, self.task_id, self.model
        )

    def dir_under(self, artifacts: Path) -> Path:
        return (
            artifacts
            / self.label
            / f"{self.split}-{self.seed}"
            / "runs"
            / _safe_model(self.model)
            / str(self.task_id)
        )


def _safe_model(model: str) -> str:
    return model.replace("/", "__")


def _run_id(
    label: str, split: str, seed: int, task_id: int | str, model: str
) -> str:
    return f"{label}/{split}-{seed}/{model}/{task_id}"


@dataclasses.dataclass
class RunRecord:
    """Everything one task run produced, as written to result.json."""

    label: str
    split: str
    seed: int
    task_id: int | str
    model: str
    final_check: str
    commit: str
    dirty: bool
    started_at: str
    finished_at: str
    outcome: str
    detail: str
    grader: str
    grader_correctness: bool | None
    grader_metrics_valid: bool | None
    grader_errors: list[str] = dataclasses.field(default_factory=list)
    claimed: bool | None = None
    agent_error: str | None = None
    iterations: int | None = None
    requests: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int | None = None
    agent_time_seconds: float | None = None
    wall_seconds: float = 0.0
    exit_code: int | None = None
    timed_out: bool = False
    final_checks: int | None = None
    final_rejections: int = 0
    final_infra_failures: int = 0
    final_check_ms: list[int] = dataclasses.field(default_factory=list)
    false_rejections: int | None = None
    false_rejection_unknown: int = 0
    agent_args: list[str] = dataclasses.field(default_factory=list)
    dataset_digest: str = ""
    extras: dict[str, Any] | None = None

    @property
    def run_id(self) -> str:
        return _run_id(
            self.label, self.split, self.seed, self.task_id, self.model
        )

    def to_dict(self) -> dict[str, object]:
        data = dataclasses.asdict(self)
        if self.extras is None:
            del data["extras"]
        return data

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunRecord":
        return cls(**d)


def write_record(record: RunRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_record(path: Path) -> RunRecord:
    data = json.loads(path.read_text(encoding="utf-8"))
    return RunRecord.from_dict(data)


def iter_records(artifacts: Path, label: str) -> list[RunRecord]:
    records = [
        load_record(path)
        for path in sorted((artifacts / label).glob("*/runs/*/*/result.json"))
    ]
    records.sort(key=lambda record: record.started_at)
    return records


def append_event(ledger: Path, event: dict[str, object]) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def runs_used(ledger: Path, phase: str | None = None) -> int:
    """Runs charged to the ledger, or to one phase when given.

    Without a phase: starts, manual counts and torn lines count, as
    before. With a phase: starts and manuals carrying that phase count
    (a manual without a readable count counts one); torn lines and
    events without the phase do not.
    """
    if not ledger.is_file():
        return 0
    used = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry: Any
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if entry is None:
            if phase is None:
                used += 1  # a torn line counts as used, conservatively
            continue
        if not isinstance(entry, dict):
            if phase is None:
                used += 1
            continue
        event = entry.get("event")
        if event == "start":
            if phase is None or entry.get("phase") == phase:
                used += 1
        elif event == "manual":
            if phase is not None and entry.get("phase") != phase:
                continue
            try:
                if phase is None:
                    used += int(entry.get("n", 0))
                else:
                    used += int(entry["n"])
            except (TypeError, ValueError, KeyError):
                used += 1  # an unreadable count still counts as one run
    return used


LOCK_NAME = ".batch.lock"


class BatchLocked(RuntimeError):
    """Another batch or ledger update holds the artifacts directory."""


@contextmanager
def batch_lock(root: Path) -> Iterator[None]:
    """Hold one artifacts directory for a single writer."""
    path = root / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    # Closing the stream frees the lock, also when the process dies.
    with path.open("a", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            raise BatchLocked(
                f"another batch or ledger update holds {path}; one at a "
                "time per artifacts directory"
            ) from exc
        yield


def render_row(record: RunRecord) -> str:
    """One devlog table row for a run record."""
    cells = [
        record.run_id,
        _started_utc(record),
        record.label,
        record.split,
        str(record.seed),
        str(record.task_id),
        record.model,
        record.final_check,
        record.commit[:7] + ("+" if record.dirty else ""),
        record.outcome,
        _clean(record.detail)[:120],
        record.grader,
        _yes_no(record.claimed),
        _num(record.iterations),
        _num(record.requests),
        _num(record.retries),
        _num(record.input_tokens),
        _num(record.output_tokens),
        _seconds(record.agent_time_seconds),
        _seconds(record.wall_seconds),
        _fc(record),
        _recovered(record),
        _false_rej(record),
        _artifact(record),
    ]
    return "| " + " | ".join(_clean(cell) for cell in cells) + " |"


def append_devlog_rows(
    path: Path,
    records: Sequence[RunRecord],
    *,
    title: str = DEVLOG_HEADER,
    columns: Sequence[str] = DEVLOG_COLUMNS,
    row: Callable[[RunRecord], str] = render_row,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.stat().st_size == 0:
        path.write_text(_preamble(title, columns), encoding="utf-8")
    rows = "".join(row(record) + "\n" for record in records)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(rows)


def rows_missing_from_devlog(
    path: Path, records: Sequence[RunRecord]
) -> list[RunRecord]:
    present: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("|"):
                cells = line.split("|")
                if len(cells) > 1:
                    present.add(cells[1].strip())
    return [record for record in records if record.run_id not in present]


def _preamble(title: str, columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    alignment = "| " + " | ".join(["---"] * len(columns)) + " |"
    return title + "\n" + header + "\n" + alignment + "\n"


def _clean(text: str) -> str:
    return text.replace("|", "/").replace("\r", " ").replace("\n", " ")


def _started_utc(record: RunRecord) -> str:
    moment = datetime.fromisoformat(record.started_at)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _false_rej(record: RunRecord) -> str:
    cell = _num(record.false_rejections)
    if record.false_rejection_unknown:
        cell += f" ({record.false_rejection_unknown} unknown)"
    return cell


def _yes_no(value: bool | None) -> str:
    if value is None:
        return "-"
    return "yes" if value else "no"


def _num(value: int | None) -> str:
    return "-" if value is None else str(value)


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _fc(record: RunRecord) -> str:
    if record.final_checks is None:
        return "-"
    return (
        f"{record.final_checks}/{record.final_rejections}"
        f"/{record.final_infra_failures}"
    )


def _recovered(record: RunRecord) -> str:
    if record.final_checks is None:
        return "-"
    recovered = record.final_rejections >= 1 and record.outcome == "pass"
    return "yes" if recovered else "no"


def _artifact(record: RunRecord) -> str:
    return (
        f"{record.label}/{record.split}-{record.seed}"
        f"/runs/{_safe_model(record.model)}/{record.task_id}"
    )
