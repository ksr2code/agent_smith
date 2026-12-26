"""Phase ceilings: per-phase budget counting, refusals and CLI lines."""

import json
from typing import Any

import bench_helpers
import pytest

from benchmarks import cli
from benchmarks import runner as bench_runner
from benchmarks.mbpp import MBPP_PROFILE, mbpp_build_facts
from benchmarks.profile import BenchProfile
from benchmarks.records import append_event, render_row, runs_used
from benchmarks.runner import BudgetExceeded, plan_batch, run_batch


def _stub_select(args: Any, moulinette: Any) -> list:
    raise AssertionError("select is not driven by these tests")


def _phased_profile(**overrides: Any) -> BenchProfile:
    """A minimal phased profile for direct runner and CLI drives."""
    fields: dict[str, Any] = {
        "name": "phased",
        "agent_module": "agent_mbpp",
        "cli_description": "Phased bench profile under test.",
        "run_help": "Run a phased batch and record every run",
        "artifacts_dir_name": "phased_bench",
        "devlog_file_name": "phased_devlog.md",
        "devlog_title": "# Phased bench devlog\n",
        "devlog_columns": ("run_id", "outcome"),
        "devlog_row": render_row,
        "targets": (0.80, 100.0),
        "final_check_section": lambda summary: "- Final check: -",
        "dataset_digest": lambda moulinette: "deadbeefdeadbeef",
        "select": _stub_select,
        "agent_argv": lambda cfg, task, solution, run_dir: [],
        "build_facts": mbpp_build_facts,
        "add_arguments": lambda parser: None,
        "preflight_checks": lambda args: [],
        "phases": {"gate": 5, "tune": 35},
    }
    fields.update(overrides)
    return BenchProfile(**fields)


def _events(cfg: Any) -> list[dict[str, Any]]:
    text = cfg.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_runs_used_filters_by_phase(tmp_path: Any) -> None:
    ledger = tmp_path / "ledger.jsonl"
    lines = [
        json.dumps({"event": "start", "run_id": "a"}),
        json.dumps({"event": "start", "run_id": "b", "phase": "gate"}),
        json.dumps({"event": "start", "run_id": "c", "phase": "tune"}),
        json.dumps({"event": "manual", "n": 2, "note": "paused"}),
        json.dumps({"event": "manual", "phase": "gate"}),
        "torn",
    ]
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert runs_used(ledger) == 6
    assert runs_used(ledger, phase="gate") == 2
    assert runs_used(ledger, phase="tune") == 1


def test_run_batch_refuses_when_the_phase_would_cross(tmp_path: Any) -> None:
    cfg = bench_helpers.make_cfg(
        tmp_path, phase="gate", phase_ceilings={"gate": 2}
    )
    keys = plan_batch(cfg, [1], 1)
    for index in range(2):
        append_event(
            cfg.ledger_path,
            {"event": "start", "run_id": f"seed-{index}", "phase": "gate"},
        )
    agent = bench_helpers.make_fake_agent()
    with pytest.raises(
        BudgetExceeded,
        match=r"phase gate: 2 used \+ 1 planned > 2 max \(remaining 0\)",
    ):
        run_batch(cfg, keys, grader=bench_helpers.FakeGrader(), agent=agent)
    assert agent.calls == []


def test_retry_starts_are_charged_to_the_phase(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}

    def retry(ctx: Any, facts: Any) -> bool:
        calls["n"] += 1
        return calls["n"] == 1

    profile = _phased_profile(max_attempts=2, retry=retry)
    monkeypatch.setattr(bench_runner, "profile_for", lambda name: profile)
    cfg = bench_helpers.make_cfg(
        tmp_path, phase="gate", phase_ceilings={"gate": 2}
    )
    append_event(cfg.ledger_path, {"event": "start", "run_id": "seed"})
    keys = plan_batch(cfg, [1], 1)
    agent = bench_helpers.make_fake_agent(
        solutions={
            keys[0].task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(keys[0].task_id)
                ),
            )
        }
    )
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    run_batch(cfg, keys, grader=grader, agent=agent)
    assert agent.calls == [keys[0].task_id, keys[0].task_id]
    starts = [event for event in _events(cfg) if event["event"] == "start"]
    assert [event.get("phase") for event in starts] == [None, "gate", "gate"]
    new_keys = plan_batch(cfg, [2], 1)
    assert new_keys[0] != keys[0]
    late = bench_helpers.make_fake_agent()
    with pytest.raises(
        BudgetExceeded,
        match=r"phase gate: 2 used \+ 1 planned > 2 max \(remaining 0\)",
    ):
        run_batch(cfg, new_keys, grader=grader, agent=late)
    assert late.calls == []
    assert runs_used(cfg.ledger_path) == 3


def test_start_events_carry_the_phase(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _phased_profile()
    monkeypatch.setattr(bench_runner, "profile_for", lambda name: profile)
    cfg = bench_helpers.make_cfg(tmp_path, phase="gate")
    keys = plan_batch(cfg, [1], 1)
    agent = bench_helpers.make_fake_agent(
        solutions={
            keys[0].task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(keys[0].task_id)
                ),
            )
        }
    )
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    run_batch(cfg, keys, grader=grader, agent=agent)
    events = _events(cfg)
    assert [event["event"] for event in events] == ["start", "finish"]
    assert events[0]["phase"] == "gate"
    assert "phase" not in events[1]
    assert "attempt" not in events[0]


def test_ledger_prints_per_phase_lines(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    art = tmp_path / "artifacts"
    append_event(
        art / "ledger.jsonl",
        {"event": "start", "run_id": "seed", "phase": "gate"},
    )
    argv = ["ledger", "--artifacts-dir", str(art)]
    assert cli.main(argv, _phased_profile()) == 0
    assert capsys.readouterr().out.splitlines() == [
        "ledger: 1/120 used, 119 remaining",
        "phase gate: 1/5 used, 4 remaining",
        "phase tune: 0/35 used, 35 remaining",
    ]
    argv = [
        "ledger",
        "--artifacts-dir",
        str(art),
        "--phase",
        "gate",
        "--max-phase-runs",
        "2",
    ]
    assert cli.main(argv, _phased_profile()) == 0
    assert capsys.readouterr().out.splitlines() == [
        "ledger: 1/120 used, 119 remaining",
        "phase gate: 1/2 used, 1 remaining",
        "phase tune: 0/35 used, 35 remaining",
    ]


def test_manual_event_can_carry_a_phase(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    art = tmp_path / "artifacts"
    argv = [
        "ledger",
        "--artifacts-dir",
        str(art),
        "--add-manual",
        "2",
        "--phase",
        "gate",
    ]
    assert cli.main(argv, _phased_profile()) == 0
    assert capsys.readouterr().out.splitlines() == [
        "ledger: 2/120 used, 118 remaining",
        "phase gate: 2/5 used, 3 remaining",
        "phase tune: 0/35 used, 35 remaining",
    ]
    line = (art / "ledger.jsonl").read_text(encoding="utf-8").strip()
    assert json.loads(line) == {
        "event": "manual",
        "n": 2,
        "note": "",
        "phase": "gate",
    }
    assert runs_used(art / "ledger.jsonl", phase="gate") == 2


def test_mbpp_profile_hook_defaults_are_inert() -> None:
    from benchmarks import profile

    assert MBPP_PROFILE.max_attempts == 1
    assert MBPP_PROFILE.retry is profile.no_retry
    assert MBPP_PROFILE.phases is None
    assert MBPP_PROFILE.dirty_refusal_splits == ("test",)
    assert MBPP_PROFILE.add_verbs is profile.no_verbs
