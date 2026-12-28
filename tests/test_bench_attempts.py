"""The attempt loop: retries, archival, phase refusals and interrupts."""

import json
from pathlib import Path
from typing import Any

import bench_helpers
import pytest

from benchmarks import cli
from benchmarks.mbpp import MBPP_PROFILE, mbpp_build_facts
from benchmarks.records import RunKey, append_event, load_record
from benchmarks.runner import AgentOutcome, plan_batch, run_batch, run_one


def _retry_yes_once() -> Any:
    calls = {"n": 0}

    def retry(ctx: Any, facts: Any) -> bool:
        calls["n"] += 1
        return calls["n"] == 1

    return retry


def _scripted_agent(
    script: list[tuple[int, dict[str, Any] | None]],
) -> Any:
    """An AgentCommand fake: one (exit_code, solution) entry per call."""
    calls: list[int] = []

    def agent(
        key: RunKey,
        task_file: Path,
        solution_file: Path,
        run_dir: Path,
    ) -> AgentOutcome:
        index = min(len(calls), len(script) - 1)
        calls.append(key.task_id)
        exit_code, solution = script[index]
        if solution is not None:
            solution_file.write_text(json.dumps(solution), encoding="utf-8")
        return AgentOutcome(exit_code, False, 1.5)

    agent.calls = calls
    return agent


def _events(cfg: Any) -> list[dict[str, Any]]:
    text = cfg.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _devlog_rows(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("|")
        and not line.startswith("| run_id")
        and "---" not in line
    ]


def test_two_attempts_archive_files_and_write_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", _retry_yes_once())
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    key = keys[0]
    first = bench_helpers.solution_dict(
        success=False, iterations=0, solution=""
    )
    second = bench_helpers.solution_dict(
        success=True, iterations=2, solution="patch text"
    )
    agent = _scripted_agent([(1, first), (0, second)])
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    run_batch(cfg, keys, grader=grader, agent=agent)
    assert agent.calls == [key.task_id, key.task_id]
    run_dir = key.dir_under(cfg.artifacts_dir)
    attempt_one = json.loads(
        (run_dir / "attempt-1" / "solution.json").read_text(encoding="utf-8")
    )
    assert attempt_one["success"] is False
    assert attempt_one["iterations"] == 0
    final = json.loads((run_dir / "solution.json").read_text(encoding="utf-8"))
    assert final["success"] is True
    assert final["solution"] == "patch text"
    events = _events(cfg)
    assert [event["event"] for event in events] == [
        "start",
        "finish",
        "start",
        "finish",
    ]
    assert set(events[0]) == {"event", "run_id", "ts"}
    assert set(events[1]) == {"event", "run_id", "outcome", "ts", "attempt"}
    assert events[1]["attempt"] == 1
    assert events[1]["outcome"] == "crash"
    assert set(events[2]) == {"event", "run_id", "ts", "attempt"}
    assert events[2]["attempt"] == 2
    assert set(events[3]) == {"event", "run_id", "outcome", "ts", "attempt"}
    assert events[3]["attempt"] == 2
    assert events[3]["outcome"] == "pass"
    record = load_record(run_dir / "result.json")
    assert record.outcome == "pass"
    assert record.extras == {"attempt": 2}
    assert len(_devlog_rows(cfg.devlog_path)) == 1
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "attempt-1",
        "result.json",
        "solution.json",
        "task.json",
    ]
    assert sorted(path.name for path in (run_dir / "attempt-1").iterdir()) == [
        "solution.json"
    ]


def test_retry_refused_at_the_phase_ceiling_keeps_the_first_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", lambda ctx, facts: True)
    cfg = bench_helpers.make_cfg(
        tmp_path, phase="gate", phase_ceilings={"gate": 1}
    )
    keys = plan_batch(cfg, [1], 1)
    key = keys[0]
    append_event(
        cfg.ledger_path,
        {"event": "start", "run_id": "seed", "phase": "gate"},
    )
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
    assert record.extras["retry_refused"].startswith(
        "retry refused: phase gate: 1 used + 1 planned > 1 max (remaining 0)"
    )
    assert "attempt" not in record.extras
    events = _events(cfg)
    assert [event["event"] for event in events] == [
        "start",
        "start",
        "finish",
    ]
    assert all(event.get("attempt") != 1 for event in events)
    run_dir = key.dir_under(cfg.artifacts_dir)
    assert not (run_dir / "attempt-1").exists()
    assert record.outcome == "crash"


def test_no_retry_when_the_profile_says_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", lambda ctx, facts: False)
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    key = keys[0]
    agent = _scripted_agent([(1, None)])
    result = run_batch(
        cfg, keys, grader=bench_helpers.FakeGrader(), agent=agent
    )
    assert agent.calls == [key.task_id]
    events = _events(cfg)
    assert [event["event"] for event in events] == ["start", "finish"]
    assert all("attempt" not in event for event in events)
    record = load_record(key.dir_under(cfg.artifacts_dir) / "result.json")
    assert record.extras is None
    assert not (key.dir_under(cfg.artifacts_dir) / "attempt-1").exists()
    assert [entry.outcome for entry in result.records] == ["crash"]


def test_interrupt_during_attempt_two_stops_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "max_attempts", 2)
    monkeypatch.setattr(MBPP_PROFILE, "retry", _retry_yes_once())
    real = mbpp_build_facts
    calls = {"n": 0}

    def interrupting(ctx: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(ctx)

    monkeypatch.setattr(MBPP_PROFILE, "build_facts", interrupting)
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    key = keys[0]
    agent = _scripted_agent([(1, None)])
    with pytest.raises(KeyboardInterrupt):
        run_batch(cfg, keys, grader=bench_helpers.FakeGrader(), agent=agent)
    assert agent.calls == [key.task_id]
    record = load_record(key.dir_under(cfg.artifacts_dir) / "result.json")
    assert record.outcome == "infra"
    assert record.detail == "interrupted by operator"
    assert record.extras == {"attempt": 2}
    events = _events(cfg)
    assert [event["event"] for event in events] == [
        "start",
        "finish",
        "start",
        "finish",
    ]
    assert events[1]["attempt"] == 1
    assert events[3]["attempt"] == 2
    assert events[3]["outcome"] == "infra"
    assert not (keys[1].dir_under(cfg.artifacts_dir) / "result.json").is_file()


def test_retry_refusals_pairs_the_refused_records() -> None:
    refusal = "retry refused: phase gate: 1 used + 1 planned > 1 max"
    refused = bench_helpers.make_record(extras={"retry_refused": refusal})
    assert cli.retry_refusals([refused]) == [(refused.run_id, refusal)]
    assert cli.retry_refusals([bench_helpers.make_record()]) == []
    assert cli.retry_refusals([bench_helpers.make_record(extras={})]) == []
    retried = bench_helpers.make_record(extras={"attempt": 2})
    assert cli.retry_refusals([retried]) == []
    mixed = [
        bench_helpers.make_record(),
        refused,
        bench_helpers.make_record(extras={}),
    ]
    assert cli.retry_refusals(mixed) == [(refused.run_id, refusal)]
