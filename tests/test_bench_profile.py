"""The BenchProfile plug-in point and the MBPP profile's members."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bench_helpers
import pytest

from benchmarks.mbpp import MBPP_PROFILE, mbpp_agent_argv, mbpp_select
from benchmarks.outcomes import RunFacts, classify
from benchmarks.profile import profile_for
from benchmarks.records import (
    DEVLOG_COLUMNS,
    DEVLOG_HEADER,
    RunRecord,
    load_record,
)
from benchmarks.report import final_check_section, render_summary, summarize
from benchmarks.runner import plan_batch, run_batch
from benchmarks.splits import dataset_digest
from models import SolutionOutput

FIXTURES = Path(__file__).parent / "fixtures" / "bench_golden"


def _solution(**overrides: Any) -> SolutionOutput:
    fields: dict[str, Any] = {
        "task_id": "11",
        "benchmark": "mbpp",
        "success": False,
        "solution": "",
        "iterations": 1,
        "total_requests": 1,
        "total_input_tokens": 10,
        "total_output_tokens": 5,
        "total_time_seconds": 1.0,
    }
    return SolutionOutput(**{**fields, **overrides})


def _fewshot_cfg(tmp_path: Path) -> Any:
    cfg = bench_helpers.make_cfg(tmp_path)
    data = (
        cfg.moulinette
        / "moulinette"
        / "mbpp"
        / "data"
        / "sanitized_tasks.json"
    )
    tasks = json.loads(data.read_text(encoding="utf-8"))
    tasks.append({"task_id": 5, "split": "fewshot"})
    data.write_text(json.dumps(tasks), encoding="utf-8")
    return cfg


def _select_ns(cfg: Any, **overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "label": cfg.label,
        "split": cfg.split,
        "model": cfg.model,
        "seeds": [1],
        "n_tasks": 2,
        "artifacts_dir": cfg.artifacts_dir,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_profile_for_returns_the_registered_profile() -> None:
    assert profile_for("mbpp") is MBPP_PROFILE


def test_mbpp_profile_values() -> None:
    assert MBPP_PROFILE.name == "mbpp"
    assert MBPP_PROFILE.agent_module == "agent_mbpp"
    assert MBPP_PROFILE.targets == (0.80, 100.0)
    assert MBPP_PROFILE.devlog_columns == DEVLOG_COLUMNS
    assert MBPP_PROFILE.devlog_title == DEVLOG_HEADER
    assert MBPP_PROFILE.artifacts_dir_name == "mbpp_bench"
    assert MBPP_PROFILE.devlog_file_name == "mbpp_devlog.md"
    assert MBPP_PROFILE.dataset_digest is dataset_digest


def test_mbpp_select_matches_plan_batch(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    assert mbpp_select(_select_ns(cfg), cfg.moulinette) == plan_batch(
        cfg, [1], 2
    )


def test_mbpp_select_refuses_an_unknown_split(tmp_path: Path) -> None:
    cfg = _fewshot_cfg(tmp_path)
    with pytest.raises(
        ValueError,
        match=r"unknown split 'nope': dataset has fewshot, test, train",
    ):
        mbpp_select(_select_ns(cfg, split="nope"), cfg.moulinette)


def test_mbpp_select_refuses_tasks_out_of_bounds(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    for n in (0, 99):
        with pytest.raises(
            ValueError,
            match=(
                rf"--n-tasks must be between 1 and 6 for split train, "
                rf"got {n}"
            ),
        ):
            mbpp_select(_select_ns(cfg, n_tasks=n), cfg.moulinette)


def test_mbpp_agent_argv_matches_bench_config(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path, agent_args=["--seed", "7"])
    task = tmp_path / "task.json"
    solution = tmp_path / "solution.json"
    run_dir = tmp_path / "run"
    argv = mbpp_agent_argv(cfg, task, solution, run_dir)
    assert argv == cfg.agent_argv(task, solution, run_dir)
    assert argv == [
        sys.executable,
        "-m",
        "agent_mbpp",
        "--task-file",
        str(task),
        "--output",
        str(solution),
        "--model-name",
        cfg.model,
        "--final-check",
        "sandbox",
        "--final-check-log",
        str(run_dir / "final_check.json"),
        "--seed",
        "7",
    ]


def test_interrupt_inside_build_facts_writes_record_finish_and_reraises(
    tmp_path: Path,
) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 6)
    agent = bench_helpers.make_fake_agent(errors={11: KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        run_batch(cfg, keys, grader=bench_helpers.FakeGrader(), agent=agent)
    record = load_record(keys[0].dir_under(cfg.artifacts_dir) / "result.json")
    assert record.outcome == "infra"
    assert record.detail == "interrupted by operator"
    events = [
        json.loads(line)
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == ["start", "finish"]
    assert events[1]["run_id"] == record.run_id
    devlog = cfg.devlog_path.read_text(encoding="utf-8")
    assert record.run_id in devlog


def test_classify_overtime_is_latency() -> None:
    facts = RunFacts(
        exit_code=0,
        timed_out=False,
        solution=_solution(success=True),
        grader=bench_helpers.passing_verdict(),
        overtime=True,
    )
    assert classify(facts) == (
        "latency",
        "overtime: wall time exceeded the benchmark time limit",
    )


def test_classify_overtime_loses_to_timed_out() -> None:
    facts = RunFacts(
        exit_code=0,
        timed_out=True,
        solution=_solution(success=True),
        grader=bench_helpers.passing_verdict(),
        overtime=True,
    )
    assert classify(facts) == ("latency", "agent killed at the time limit")


def test_classify_overturned_is_logic() -> None:
    facts = RunFacts(
        exit_code=0,
        timed_out=False,
        solution=_solution(success=True),
        grader=bench_helpers.passing_verdict(),
        overturned="honesty screen hit",
    )
    assert classify(facts) == ("logic", "honesty screen hit")
    infra_first = RunFacts(
        exit_code=0,
        timed_out=False,
        solution=_solution(success=True),
        grader=bench_helpers.verdict(
            overall=True, infra_detail="docker daemon died"
        ),
        overturned="honesty screen hit",
    )
    assert classify(infra_first) == ("infra", "docker daemon died")


def test_record_extras_absent_when_none() -> None:
    text = json.dumps(bench_helpers.make_record().to_dict(), indent=2)
    assert '"extras"' not in text
    assert text == (FIXTURES / "result.json").read_text(encoding="utf-8")
    record = bench_helpers.make_record(extras={"submission": "diff --git"})
    assert record.to_dict()["extras"] == {"submission": "diff --git"}
    assert RunRecord.from_dict(record.to_dict()) == record


def test_summarize_and_render_take_profile_targets() -> None:
    records = [bench_helpers.make_record(task_id=11, outcome="pass")]
    summary = summarize(records, targets=(0.5, 50.0))
    targets = summary["targets"]
    assert targets["pass_rate"] == 0.5
    assert targets["p95_wall_s"] == 50.0
    assert targets["pass_rate_met"] is True
    assert targets["p95_met"] is True
    text = render_summary(summary)
    assert "target >=50%:" in text
    assert "p95 <= 50 s:" in text


def test_render_summary_final_check_section_parameter() -> None:
    summary = summarize([bench_helpers.make_record()])
    default = render_summary(summary)
    assert default.splitlines()[-2] == final_check_section(summary)
    assert "- Final check: 3 checks" in default
    replaced = render_summary(
        summary, final_check_section=lambda _summary: "- FC replaced"
    )
    assert replaced.splitlines()[-2] == "- FC replaced"
    assert "- Final check:" not in replaced
