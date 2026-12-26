"""Per-benchmark grader timeouts and string task ids."""

from pathlib import Path

import bench_helpers
from test_bench_moulinette import FakeRunner, _make_grader

from benchmarks.moulinette import (
    DUMP_TIMEOUT_S,
    PING_TIMEOUT_S,
    VALIDATE_TIMEOUT_S,
    CommandResult,
    Grader,
)
from benchmarks.records import RunKey, RunRecord


def test_mbpp_timeouts_are_unchanged() -> None:
    from benchmarks.moulinette import GraderTimeouts, grader_timeouts

    assert grader_timeouts("mbpp") == GraderTimeouts(120.0, 240.0, 60.0)
    assert (DUMP_TIMEOUT_S, VALIDATE_TIMEOUT_S, PING_TIMEOUT_S) == (
        120.0,
        240.0,
        60.0,
    )


def test_dump_validate_ping_use_the_benchmarks_timeouts(
    tmp_path: Path,
) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    runner = FakeRunner(
        CommandResult(returncode=0, stdout="", stderr="", timed_out=False)
    )
    grader = Grader(grader_dir, run=runner)
    task_file = tmp_path / "task.json"
    task_file.write_text("{}", encoding="utf-8")
    solution_file = tmp_path / "solution.json"
    solution_file.write_text("{}", encoding="utf-8")
    output = tmp_path / "artifacts" / "task.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("{}", encoding="utf-8")
    grader.dump("mbpp", 11, output)
    grader.validate("mbpp", task_file, solution_file)
    grader.ping()
    assert [call[3] for call in runner.calls] == [
        DUMP_TIMEOUT_S,
        VALIDATE_TIMEOUT_S,
        PING_TIMEOUT_S,
    ]


def test_dump_takes_a_string_task_id(tmp_path: Path) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    runner = FakeRunner(
        CommandResult(returncode=0, stdout="", stderr="", timed_out=False),
        create_output=True,
    )
    output = tmp_path / "artifacts" / "task.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    Grader(grader_dir, run=runner).dump("mbpp", "sympy__sympy-14711", output)
    cmd = runner.calls[0][0]
    assert cmd[cmd.index("--task-id") + 1] == "sympy__sympy-14711"


def test_run_key_and_record_take_string_task_ids(tmp_path: Path) -> None:
    key = RunKey("L", "holdout", 1, "sympy__sympy-14711", "m")
    assert key.run_id == "L/holdout-1/m/sympy__sympy-14711"
    assert (
        key.dir_under(tmp_path)
        .as_posix()
        .endswith("runs/m/sympy__sympy-14711")
    )
    record = bench_helpers.make_record(task_id="sympy__sympy-14711")
    restored = RunRecord.from_dict(record.to_dict())
    assert restored == record
    assert restored.task_id == "sympy__sympy-14711"
