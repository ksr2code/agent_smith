"""Run records: keys, JSON round trip, ledger counts, devlog rows."""

import os
from pathlib import Path

import bench_helpers

from benchmarks import records as bench_records
from benchmarks.records import (
    DEVLOG_COLUMNS,
    RunKey,
    RunRecord,
    append_devlog_rows,
    append_event,
    iter_records,
    load_record,
    rows_missing_from_devlog,
    runs_used,
    write_record,
)

EXPECTED_HEADER = """\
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


def test_run_id_and_dir_sanitise_the_model_name(tmp_path: Path) -> None:
    key = RunKey("L", "test", 1, 11, "a/b")
    assert key.run_id == "L/test-1/a/b/11"
    run_dir = key.dir_under(tmp_path)
    assert run_dir.name == "11"
    assert run_dir.parent.name == "a__b"
    assert run_dir.relative_to(tmp_path).as_posix() == "L/test-1/runs/a__b/11"


def test_record_round_trip() -> None:
    record = bench_helpers.make_record(detail="first line\nsecond | line")
    assert RunRecord.from_dict(record.to_dict()) == record


def test_write_record_is_atomic_and_loadable(
    tmp_path: Path, monkeypatch
) -> None:
    record = bench_helpers.make_record()
    path = RunKey("L", "train", 1, 11, "m").dir_under(tmp_path) / "result.json"
    real_replace = os.replace
    replaces: list[tuple[Path, Path]] = []

    def recording_replace(src: Path, dst: Path) -> None:
        replaces.append((src, dst))
        real_replace(src, dst)

    monkeypatch.setattr(bench_records.os, "replace", recording_replace)
    write_record(record, path)
    assert replaces == [(path.with_name(".result.json.tmp"), path)]
    assert [entry.name for entry in path.parent.iterdir()] == ["result.json"]
    assert load_record(path) == record


def test_iter_records_reads_one_label_in_time_order(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    early = bench_helpers.make_record(
        label="L", task_id=11, started_at="2026-01-02T00:00:00+00:00"
    )
    late = bench_helpers.make_record(
        label="L", task_id=12, started_at="2026-01-01T00:00:00+00:00"
    )
    other = bench_helpers.make_record(
        label="Other", task_id=13, started_at="2026-01-03T00:00:00+00:00"
    )
    for record in (late, other, early):
        key = RunKey(
            record.label,
            record.split,
            record.seed,
            record.task_id,
            record.model,
        )
        write_record(record, key.dir_under(artifacts) / "result.json")
    RunKey("L", "train", 1, 99, "m").dir_under(artifacts).mkdir(parents=True)
    loaded = iter_records(artifacts, "L")
    assert [record.task_id for record in loaded] == [12, 11]


def test_ledger_counts_starts_and_manual_events(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    assert runs_used(ledger) == 0
    append_event(ledger, {"event": "start", "run_id": "a"})
    append_event(ledger, {"event": "start", "run_id": "b"})
    append_event(ledger, {"event": "finish", "run_id": "a"})
    append_event(ledger, {"event": "manual", "n": 3})
    assert runs_used(ledger) == 5


def test_runs_used_never_raises_and_counts_torn_lines_as_used(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    assert runs_used(ledger) == 0
    ledger.write_text(
        '{"event": "start"}\n'
        'torn line {"event": "sta\n'
        "\n"
        "[1, 2]\n"
        '{"event": "manual", "n": 3}\n',
        encoding="utf-8",
    )
    assert runs_used(ledger) == 6


def test_runs_used_counts_an_unreadable_manual_n_as_one(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        '{"event": "manual", "n": null}\n{"event": "manual", "n": "two"}\n',
        encoding="utf-8",
    )
    assert runs_used(ledger) == 2


def test_devlog_creates_header_once_and_only_appends(tmp_path: Path) -> None:
    path = tmp_path / "devlog.md"
    table_header = "| " + " | ".join(DEVLOG_COLUMNS) + " |"
    append_devlog_rows(path, [bench_helpers.make_record(task_id=11)])
    text = path.read_text(encoding="utf-8")
    assert text.startswith(EXPECTED_HEADER + "\n")
    assert text.count(table_header) == 1
    assert bench_helpers.make_record(task_id=11).run_id in text
    append_devlog_rows(path, [bench_helpers.make_record(task_id=12)])
    grown = path.read_text(encoding="utf-8")
    assert grown.startswith(text)
    assert grown.count(table_header) == 1


def test_rows_missing_from_devlog(tmp_path: Path) -> None:
    path = tmp_path / "devlog.md"
    logged = bench_helpers.make_record(task_id=11)
    missing = bench_helpers.make_record(task_id=12)
    append_devlog_rows(path, [logged])
    assert rows_missing_from_devlog(path, [logged, missing]) == [missing]
    append_devlog_rows(path, [missing])
    assert rows_missing_from_devlog(path, [logged, missing]) == []


def test_devlog_row_is_one_line_without_stray_pipes(tmp_path: Path) -> None:
    path = tmp_path / "devlog.md"
    record = bench_helpers.make_record(detail="a|b\nc")
    append_devlog_rows(path, [record])
    rows = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("|") and record.run_id in line
    ]
    assert len(rows) == 1
    pieces = rows[0].split("|")
    assert pieces[0] == ""
    assert pieces[-1] == ""
    assert len(pieces) == len(DEVLOG_COLUMNS) + 2
    assert "a/b c" in rows[0]


def test_unknown_probes_show_in_the_row_and_old_records_still_load(
    tmp_path: Path,
) -> None:
    # Catches: the devlog row hiding an undecided recheck, or a record
    # written before the count existed failing to load.
    partial = bench_helpers.make_record(false_rejection_unknown=2)
    devlog = tmp_path / "devlog.md"
    append_devlog_rows(devlog, [partial])
    assert "| 0 (2 unknown) |" in devlog.read_text(encoding="utf-8")
    clean = bench_helpers.make_record(false_rejections=3)
    append_devlog_rows(devlog, [clean])
    assert "| 3 |" in devlog.read_text(encoding="utf-8").splitlines()[-1]
    old = {
        name: value
        for name, value in partial.to_dict().items()
        if name != "false_rejection_unknown"
    }
    assert RunRecord.from_dict(old).false_rejection_unknown == 0
