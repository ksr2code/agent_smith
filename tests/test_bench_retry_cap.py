"""Retry ceilings: a retry respects the run cap and the phase."""

from pathlib import Path
from typing import Any

import bench_helpers
import pytest
from test_bench_attempts import _events, _scripted_agent

from benchmarks.mbpp import MBPP_PROFILE
from benchmarks.records import RunKey
from benchmarks.runner import plan_batch, run_batch, run_one


def _keys_11_and_12(cfg: Any) -> list[RunKey]:
    return [
        RunKey(cfg.label, cfg.split, 1, task_id, cfg.model)
        for task_id in (11, 12)
    ]


def _passing_grader() -> bench_helpers.FakeGrader:
    return bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )


def test_retry_refused_at_the_run_cap_keeps_the_first_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", lambda ctx, facts: True)
    cfg = bench_helpers.make_cfg(tmp_path, max_total_runs=1)
    keys = plan_batch(cfg, [1], 1)
    key = keys[0]
    agent = _scripted_agent([(1, None)])
    record = run_one(
        cfg,
        key,
        grader=bench_helpers.FakeGrader(),
        agent=agent,
        commit="abc1234",
        dirty=False,
    )
    assert agent.calls == [key.task_id]
    assert record.extras is not None
    assert record.extras["retry_refused"] == (
        "retry refused: run cap: 1 used + 1 planned > 1 max (remaining 0)"
    )
    assert "attempt" not in record.extras
    assert [event["event"] for event in _events(cfg)] == ["start", "finish"]
    run_dir = key.dir_under(cfg.artifacts_dir)
    assert not (run_dir / "attempt-1").exists()
    assert record.outcome == "crash"


def test_retry_refused_keeps_room_for_admitted_first_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", lambda ctx, facts: True)
    cfg = bench_helpers.make_cfg(tmp_path, max_total_runs=2)
    keys = _keys_11_and_12(cfg)
    second = bench_helpers.solution_dict(
        success=True, iterations=2, solution="patch text"
    )
    agent = _scripted_agent([(1, None), (0, second)])
    result = run_batch(cfg, keys, grader=_passing_grader(), agent=agent)
    assert agent.calls == [11, 12]
    assert result.records[0].extras is not None
    assert result.records[0].extras["retry_refused"] == (
        "retry refused: run cap: 1 used + 2 planned > 2 max (remaining 1)"
    )
    assert result.records[1].outcome == "pass"
    starts = [event for event in _events(cfg) if event["event"] == "start"]
    assert len(starts) == 2


def test_retry_runs_when_the_run_cap_has_slack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", lambda ctx, facts: True)
    cfg = bench_helpers.make_cfg(tmp_path, max_total_runs=3)
    keys = _keys_11_and_12(cfg)
    second = bench_helpers.solution_dict(
        success=True, iterations=2, solution="patch text"
    )
    agent = _scripted_agent([(1, None), (0, second)])
    result = run_batch(cfg, keys, grader=_passing_grader(), agent=agent)
    assert agent.calls == [11, 11, 12]
    assert result.records[0].extras == {"attempt": 2}
    assert result.records[1].outcome == "pass"
    starts = [event for event in _events(cfg) if event["event"] == "start"]
    assert len(starts) == 3


def test_retry_refused_by_the_phase_keeps_room_for_admitted_first_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", lambda ctx, facts: True)
    monkeypatch.setattr(MBPP_PROFILE, "phases", {"gate": 5})
    cfg = bench_helpers.make_cfg(
        tmp_path,
        max_total_runs=120,
        phase="gate",
        phase_ceilings={"gate": 2},
    )
    keys = _keys_11_and_12(cfg)
    second = bench_helpers.solution_dict(
        success=True, iterations=2, solution="patch text"
    )
    agent = _scripted_agent([(1, None), (0, second)])
    result = run_batch(cfg, keys, grader=_passing_grader(), agent=agent)
    assert agent.calls == [11, 12]
    assert result.records[0].extras is not None
    assert result.records[0].extras["retry_refused"] == (
        "retry refused: phase gate: 1 used + 2 planned > 2 max (remaining 1)"
    )
    assert result.records[1].outcome == "pass"
    starts = [event for event in _events(cfg) if event["event"] == "start"]
    assert len(starts) == 2
