"""The batch runner: planning, budget, dirty-tree guard, run recording."""

import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import bench_helpers
import pytest

from benchmarks import records as bench_records
from benchmarks import runner as bench_runner
from benchmarks.mbpp import MBPP_PROFILE
from benchmarks.moulinette import GraderError, GraderVerdict
from benchmarks.records import (
    RunKey,
    RunRecord,
    append_event,
    load_record,
    runs_used,
    write_record,
)
from benchmarks.runner import (
    AgentOutcome,
    BatchResult,
    BenchConfig,
    BudgetExceeded,
    DirtyTree,
    git_state,
    plan_batch,
    read_limits,
    run_batch,
    run_one,
    spawn_agent,
)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_plan_batch_skips_keys_with_a_record(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    assert [key.task_id for key in keys] == sorted(key.task_id for key in keys)
    existing = keys[0]
    record = bench_helpers.make_record(
        label=existing.label,
        split=existing.split,
        seed=existing.seed,
        task_id=existing.task_id,
        model=existing.model,
    )
    write_record(record, existing.dir_under(cfg.artifacts_dir) / "result.json")
    again = plan_batch(cfg, [1], 3)
    assert existing not in again
    assert len(again) == 2


def test_plan_batch_dedupes_repeated_seeds(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [3, 3], 2)
    once = plan_batch(cfg, [3], 2)
    assert keys == once
    assert [key.task_id for key in keys] == sorted(key.task_id for key in keys)


def test_run_batch_runs_a_duplicated_key_once(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    duplicated = [keys[0], keys[0]]
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            keys[0].task_id: (
                0,
                False,
                bench_helpers.solution_dict(success=True),
            )
        }
    )
    result = run_batch(cfg, duplicated, grader=grader, agent=agent)
    assert agent.calls == [keys[0].task_id]
    assert [record.outcome for record in result.records] == ["pass"]
    devlog = cfg.devlog_path.read_text(encoding="utf-8")
    assert devlog.count(keys[0].run_id) == 1
    events = [
        json.loads(line)
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == ["start", "finish"]
    run_dir = keys[0].dir_under(cfg.artifacts_dir)
    saved = (run_dir / "result.json").read_bytes()
    before = _snapshot(tmp_path)
    assert run_batch(cfg, duplicated, grader=grader, agent=agent).records == []
    assert agent.calls == [keys[0].task_id]
    assert _snapshot(tmp_path) == before
    assert (run_dir / "result.json").read_bytes() == saved


def test_run_batch_refuses_to_exceed_the_budget_before_any_run(
    tmp_path: Path,
) -> None:
    cfg = bench_helpers.make_cfg(tmp_path, max_total_runs=120)
    keys = plan_batch(cfg, [1], 2)
    assert len(keys) == 2
    for used in range(119):
        append_event(cfg.ledger_path, {"event": "start", "run_id": used})
    grader = bench_helpers.FakeGrader()
    agent = bench_helpers.make_fake_agent()
    with pytest.raises(BudgetExceeded) as excinfo:
        run_batch(cfg, keys, grader=grader, agent=agent)
    message = str(excinfo.value)
    assert "119" in message and "2" in message and "1" in message
    assert agent.calls == []
    assert grader.dump_calls == []
    assert runs_used(cfg.ledger_path) == 119


def test_run_batch_refuses_a_dirty_test_split(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path, split="test")
    keys = plan_batch(cfg, [1], 2)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        }
    )
    with pytest.raises(DirtyTree):
        run_batch(
            cfg,
            keys,
            grader=grader,
            agent=agent,
            git_state_fn=lambda _: ("abc1234", True),
        )
    assert agent.calls == []
    lenient = bench_helpers.make_cfg(tmp_path, split="test", allow_dirty=True)
    result = run_batch(
        lenient,
        keys,
        grader=grader,
        agent=agent,
        git_state_fn=lambda _: ("abc1234", True),
    )
    assert [record.outcome for record in result.records] == ["pass", "pass"]


def test_train_split_runs_on_a_dirty_tree(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            keys[0].task_id: (
                0,
                False,
                bench_helpers.solution_dict(success=True),
            )
        }
    )
    result = run_batch(
        cfg,
        keys,
        grader=grader,
        agent=agent,
        git_state_fn=lambda _: ("abc1234", True),
    )
    assert result.records[0].outcome == "pass"
    assert result.records[0].commit == "abc1234"
    assert result.records[0].dirty is True


def test_layer_errors_never_abort_the_batch(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    grader = bench_helpers.FakeGrader(
        dump_error={keys[1].task_id: "disk full"},
        validate_results={"solution.json": bench_helpers.passing_verdict()},
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        }
    )
    result = run_batch(cfg, keys, grader=grader, agent=agent)
    assert [record.outcome for record in result.records] == [
        "pass",
        "infra",
        "pass",
    ]
    assert result.exit_code == 1
    assert "dump failed: disk full" in result.records[1].detail
    devlog = cfg.devlog_path.read_text(encoding="utf-8")
    for record in result.records:
        assert record.run_id in devlog


CASES = [
    ("timed_out", (None, True, None), "latency"),
    ("exit_1", (1, False, bench_helpers.solution_dict()), "crash"),
    ("no_artifact", (0, False, None), "crash"),
]


@pytest.mark.parametrize(
    ("name", "script", "expected"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_agent_outcomes_map_to_their_categories(
    tmp_path: Path, name: str, script: tuple, expected: str
) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.failing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(solutions={keys[0].task_id: script})
    record = run_one(
        cfg, keys[0], grader=grader, agent=agent, commit="abc1234", dirty=False
    )
    assert record.outcome == expected


def test_a_harness_error_becomes_an_infra_record(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        },
        errors={keys[1].task_id: RuntimeError("boom")},
    )
    result = run_batch(cfg, keys, grader=grader, agent=agent)
    assert [record.outcome for record in result.records] == [
        "pass",
        "infra",
        "pass",
    ]
    assert result.exit_code == 1
    assert result.records[1].detail == "harness error: RuntimeError: boom"
    assert (keys[1].dir_under(cfg.artifacts_dir) / "result.json").is_file()


def test_a_dataset_read_failure_becomes_an_infra_record(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    real = MBPP_PROFILE.dataset_digest
    calls = {"n": 0}

    def flaky(moulinette: Path) -> str:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk")
        return real(moulinette)

    monkeypatch.setattr(MBPP_PROFILE, "dataset_digest", flaky)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        }
    )
    result = run_batch(cfg, keys, grader=grader, agent=agent)
    assert [record.outcome for record in result.records] == [
        "pass",
        "infra",
        "pass",
    ]
    assert result.records[1].detail.startswith("harness error:")
    assert result.exit_code == 1


def test_an_unwritable_ledger_never_spends_a_run(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    real = bench_runner.append_event

    def refuse(ledger: Path, event: dict) -> None:
        if event["event"] == "start":
            raise OSError("ledger unwritable")
        real(ledger, event)

    monkeypatch.setattr(bench_runner, "append_event", refuse)
    agent = bench_helpers.make_fake_agent()
    with pytest.raises(OSError):
        run_one(
            cfg,
            keys[0],
            grader=bench_helpers.FakeGrader(),
            agent=agent,
            commit="abc1234",
            dirty=False,
        )
    assert agent.calls == []
    assert runs_used(cfg.ledger_path) == 0


class _InterruptDuringGraceProc:
    """Popen double whose grace wait is hit by a second Ctrl-C."""

    def __init__(self) -> None:
        self.pid = 4242

    def wait(self, timeout: float | None = None) -> int:
        if timeout is not None:
            raise KeyboardInterrupt
        return 0


def test_kill_group_reaches_sigkill_through_a_second_interrupt(
    monkeypatch,
) -> None:
    sent: list[signal.Signals] = []
    monkeypatch.setattr(
        bench_runner,
        "os",
        SimpleNamespace(killpg=lambda pid, sig: sent.append(sig)),
    )
    bench_runner._kill_group(_InterruptDuringGraceProc())
    assert sent == [signal.SIGTERM, signal.SIGKILL]


def test_a_probe_failure_keeps_the_real_outcome(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    key = keys[0]
    run_dir = key.dir_under(cfg.artifacts_dir)
    sidecar = {
        "arm": "mcp",
        "checks": 1,
        "rejections": 1,
        "infra_failures": 0,
        "durations_ms": [10],
        "rejected": [{"check": 1, "answer": "def one():\n    return 1"}],
    }
    grader = bench_helpers.FakeGrader(
        validate_results={
            str(run_dir / "solution.json"): bench_helpers.passing_verdict(),
            "rejected_check_1.json": RuntimeError("probe boom"),
        }
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
        },
        final_checks={key.task_id: sidecar},
    )
    record = run_one(
        cfg, key, grader=grader, agent=agent, commit="abc1234", dirty=False
    )
    assert record.outcome == "pass"
    assert record.false_rejections == 0
    assert record.false_rejection_unknown == 1


def test_a_dump_failure_appends_no_start_event(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    grader = bench_helpers.FakeGrader(dump_error={keys[0].task_id: "no net"})
    agent = bench_helpers.make_fake_agent(
        solutions={
            keys[0].task_id: (
                0,
                False,
                bench_helpers.solution_dict(success=True),
            )
        }
    )
    result = run_batch(cfg, keys, grader=grader, agent=agent)
    events = [
        json.loads(line)
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == ["finish"]
    assert events[0]["run_id"] == keys[0].run_id
    assert result.records[0].outcome == "infra"


def test_a_malformed_sidecar_becomes_an_infra_record(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        },
        final_checks={keys[1].task_id: [1, 2]},
    )
    result = run_batch(cfg, keys, grader=grader, agent=agent)
    assert [record.outcome for record in result.records] == [
        "pass",
        "infra",
        "pass",
    ]
    assert result.records[1].detail.startswith("harness error:")
    assert result.exit_code == 1


def test_interrupt_writes_the_row_then_stops(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    agent = bench_helpers.make_fake_agent(
        errors={keys[0].task_id: KeyboardInterrupt()}
    )
    with pytest.raises(KeyboardInterrupt):
        run_batch(cfg, keys, grader=bench_helpers.FakeGrader(), agent=agent)
    run_dirs = [key.dir_under(cfg.artifacts_dir) for key in keys]
    saved = [
        load_record(run_dir / "result.json")
        for run_dir in run_dirs
        if (run_dir / "result.json").is_file()
    ]
    assert len(saved) == 1
    assert saved[0].outcome == "infra"
    assert saved[0].detail == "interrupted by operator"
    assert saved[0].run_id in cfg.devlog_path.read_text(encoding="utf-8")
    events = [
        json.loads(line)
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == ["start", "finish"]
    assert events[0]["run_id"] == saved[0].run_id
    assert events[1]["run_id"] == saved[0].run_id


def test_pacing_between_runs(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    solutions = {
        keys[0].task_id: (
            0,
            False,
            bench_helpers.solution_dict(
                error="LLM generation failed: rate limited"
            ),
        ),
        keys[1].task_id: (
            0,
            False,
            bench_helpers.solution_dict(success=True),
        ),
        keys[2].task_id: (
            0,
            False,
            bench_helpers.solution_dict(success=True),
        ),
    }
    grader = bench_helpers.FakeGrader(
        validate_results={
            str(
                keys[0].dir_under(cfg.artifacts_dir) / "solution.json"
            ): bench_helpers.failing_verdict(),
            str(
                keys[1].dir_under(cfg.artifacts_dir) / "solution.json"
            ): bench_helpers.passing_verdict(),
            str(
                keys[2].dir_under(cfg.artifacts_dir) / "solution.json"
            ): bench_helpers.passing_verdict(),
        }
    )
    agent = bench_helpers.make_fake_agent(solutions=solutions)
    sleeps: list[float] = []
    result = run_batch(
        cfg, keys, grader=grader, agent=agent, sleep=sleeps.append
    )
    assert [record.outcome for record in result.records] == [
        "provider",
        "pass",
        "pass",
    ]
    assert sleeps == [cfg.provider_cooldown_s, cfg.pause_s]


def test_false_rejections_are_probed_with_the_grader(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 1)
    key = keys[0]
    run_dir = key.dir_under(cfg.artifacts_dir)
    sidecar = {
        "arm": "mcp",
        "checks": 3,
        "rejections": 2,
        "infra_failures": 0,
        "durations_ms": [10, 20, 30],
        "rejected": [
            {"check": 1, "answer": "def one():\n    return 1"},
            {"check": 2, "answer": "def two():\n    return 2"},
        ],
    }
    grader = bench_helpers.FakeGrader(
        validate_results={
            str(run_dir / "solution.json"): bench_helpers.passing_verdict(),
            "rejected_check_1.json": bench_helpers.passing_verdict(),
            "rejected_check_2.json": bench_helpers.failing_verdict(),
        }
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id), solution="kept"
                ),
            )
        },
        final_checks={key.task_id: sidecar},
    )
    record = run_one(
        cfg, key, grader=grader, agent=agent, commit="abc1234", dirty=False
    )
    assert record.false_rejections == 1
    for index, answer in (
        (1, "def one():\n    return 1"),
        (2, "def two():\n    return 2"),
    ):
        probe = json.loads(
            (run_dir / f"rejected_check_{index}.json").read_text(
                encoding="utf-8"
            )
        )
        assert probe["solution"] == answer
        assert probe["success"] is True
    probes = [
        call
        for call in grader.validate_calls
        if call.solution_file.name.startswith("rejected_check_")
    ]
    assert [call.skip_metrics for call in probes] == [True, True]
    main = [
        call
        for call in grader.validate_calls
        if call.solution_file.name == "solution.json"
    ]
    assert [call.skip_metrics for call in main] == [False]


def test_second_batch_neither_reruns_nor_overwrites(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 2)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        }
    )
    run_batch(cfg, keys, grader=grader, agent=agent)
    before = _snapshot(tmp_path)
    calls_after_first = list(agent.calls)
    assert plan_batch(cfg, [1], 2) == []
    result = run_batch(cfg, keys, grader=grader, agent=agent)
    assert result.records == []
    assert agent.calls == calls_after_first
    assert len(grader.validate_calls) == len(keys)
    assert _snapshot(tmp_path) == before


def test_agent_argv_carries_the_arm_and_the_sidecar_path(
    tmp_path: Path,
) -> None:
    cfg = bench_helpers.make_cfg(tmp_path, agent_args=["--seed", "7"])
    task = tmp_path / "task.json"
    solution = tmp_path / "solution.json"
    run_dir = tmp_path / "run"
    assert cfg.agent_argv(task, solution, run_dir) == [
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


@pytest.mark.skipif(
    shutil.which("pgrep") is None, reason="pgrep is not available"
)
def test_spawn_agent_kills_the_whole_group_on_timeout(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    argv = [
        sys.executable,
        "-c",
        (
            "import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(60)']); time.sleep(60)"
        ),
    ]
    outcome = spawn_agent(
        argv, cwd=tmp_path, env=None, timeout=1.0, run_dir=run_dir
    )
    assert outcome.timed_out is True
    assert outcome.exit_code is None
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        listing = subprocess.run(
            ["pgrep", "-f", "time.sleep(60)"],
            capture_output=True,
            check=False,
        )
        if listing.returncode != 0:
            break
        time.sleep(0.1)
    survivor = subprocess.run(
        ["pgrep", "-f", "time.sleep(60)"],
        capture_output=True,
        check=False,
    )
    assert survivor.stdout == b""
    assert (run_dir / "stdout.log").is_file()
    assert (run_dir / "stderr.log").is_file()


def test_git_state_reports_commit_and_dirty(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
        )

    git("init")
    git(
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "--allow-empty",
        "-m",
        "init",
    )
    commit, dirty = git_state(repo)
    assert len(commit) >= 7
    assert dirty is False
    (repo / "scratch.txt").write_text("x", encoding="utf-8")
    assert git_state(repo) == (commit, True)


def test_read_limits_reads_the_named_benchmark(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    limits = {
        "max_iterations": 10,
        "max_input_tokens": 6000,
        "max_output_tokens": 1500,
        "max_time_seconds": 120.0,
    }
    path.write_text(json.dumps({"limits": {"mbpp": limits}}), encoding="utf-8")
    assert read_limits(path, "mbpp") == limits
    with pytest.raises(ValueError, match="swebench"):
        read_limits(path, "swebench")


def _ledger_events(cfg: BenchConfig) -> list[dict[str, object]]:
    text = cfg.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_one_slot_left_two_contenders_the_same_key(tmp_path: Path) -> None:
    # Catches: two batches both passing the budget check before either
    # writes a start event, so one slot is spent twice.
    cfg = bench_helpers.make_cfg(tmp_path, max_total_runs=1)
    (key,) = plan_batch(cfg, [1], 1)
    run_dir = key.dir_under(cfg.artifacts_dir)
    finishing = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
        }
    )
    grader = bench_helpers.FakeGrader(
        validate_results={
            str(run_dir / "solution.json"): bench_helpers.passing_verdict()
        }
    )
    inside = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    errors: list[BaseException] = []
    results: list[BatchResult] = []

    def holder(k: RunKey, *paths: Path) -> AgentOutcome:
        calls.append("holder")
        inside.set()
        release.wait(10)
        return finishing(k, *paths)

    def latecomer(k: RunKey, *paths: Path) -> AgentOutcome:
        calls.append("latecomer")
        raise AssertionError("the latecomer ran the agent")

    def contend() -> None:
        try:
            results.append(
                run_batch(
                    cfg,
                    [key],
                    grader=grader,
                    agent=holder,
                    sleep=lambda s: None,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=contend)
    thread.start()
    try:
        assert inside.wait(10), "the holder never reached its agent"
        with pytest.raises(bench_records.BatchLocked) as refused:
            run_batch(
                cfg,
                [key],
                grader=grader,
                agent=latecomer,
                sleep=lambda s: None,
            )
    finally:
        release.set()
        thread.join(10)
    assert errors == []
    assert not thread.is_alive()
    lock = cfg.artifacts_dir / ".batch.lock"
    assert str(refused.value) == (
        f"another batch or ledger update holds {lock}; "
        "one at a time per artifacts directory"
    )
    assert calls == ["holder"]
    assert [record.outcome for record in results[0].records] == ["pass"]
    assert [event["event"] for event in _ledger_events(cfg)] == [
        "start",
        "finish",
    ]
    found = list(cfg.artifacts_dir.glob("*/*/runs/*/*/result.json"))
    assert found == [run_dir / "result.json"]


def test_a_batch_proceeds_after_an_interrupted_one(tmp_path: Path) -> None:
    # Catches: an interrupted batch keeping the artifacts directory
    # locked for the next one.
    cfg = bench_helpers.make_cfg(tmp_path)
    first, second = plan_batch(cfg, [1], 2)
    grader = bench_helpers.FakeGrader(
        validate_results={
            str(second.dir_under(cfg.artifacts_dir) / "solution.json"): (
                bench_helpers.passing_verdict()
            )
        }
    )

    def interrupt(k: RunKey, *paths: Path) -> AgentOutcome:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_batch(
            cfg, [first], grader=grader, agent=interrupt, sleep=lambda s: None
        )
    assert (cfg.artifacts_dir / ".batch.lock").is_file()
    agent = bench_helpers.make_fake_agent(
        solutions={
            second.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(second.task_id)
                ),
            )
        }
    )
    result = run_batch(
        cfg, [second], grader=grader, agent=agent, sleep=lambda s: None
    )
    assert [record.outcome for record in result.records] == ["pass"]
    assert (second.dir_under(cfg.artifacts_dir) / "result.json").is_file()


def test_the_lock_dies_with_its_holder(tmp_path: Path) -> None:
    # Catches: the lock file of a killed batch refusing every later one.
    root = tmp_path / "artifacts"
    root.mkdir()
    script = (
        "import fcntl, sys, time\n"
        "stream = open(sys.argv[1], 'a')\n"
        "fcntl.flock(stream, fcntl.LOCK_EX)\n"
        "print('locked', flush=True)\n"
        "time.sleep(60)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", script, str(root / ".batch.lock")],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        with (
            pytest.raises(bench_records.BatchLocked),
            bench_records.batch_lock(root),
        ):
            pass
    finally:
        holder.kill()
        holder.wait(10)
    with bench_records.batch_lock(root):
        pass


def _run_probed(
    tmp_path: Path, probes: list[GraderVerdict | Exception]
) -> RunRecord:
    """One passing run whose rejected answers are rechecked."""
    cfg = bench_helpers.make_cfg(tmp_path)
    (key,) = plan_batch(cfg, [1], 1)
    run_dir = key.dir_under(cfg.artifacts_dir)
    sidecar = {
        "arm": "mcp",
        "checks": len(probes),
        "rejections": len(probes),
        "infra_failures": 0,
        "durations_ms": [10] * len(probes),
        "rejected": [
            {"check": index, "answer": f"def a{index}():\n    return 1"}
            for index in range(1, len(probes) + 1)
        ],
    }
    validate_results: dict[str, GraderVerdict | Exception] = {
        str(run_dir / "solution.json"): bench_helpers.passing_verdict()
    }
    for index, probe in enumerate(probes, start=1):
        validate_results[f"rejected_check_{index}.json"] = probe
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
        },
        final_checks={key.task_id: sidecar},
    )
    return run_one(
        cfg,
        key,
        grader=bench_helpers.FakeGrader(validate_results=validate_results),
        agent=agent,
        commit="abc1234",
        dirty=False,
    )


@pytest.mark.parametrize(
    ("probes", "expected"),
    [
        ([bench_helpers.passing_verdict()], (1, 0)),
        ([bench_helpers.failing_verdict()], (0, 0)),
        ([bench_helpers.verdict(overall=None)], (0, 1)),
        (
            [
                bench_helpers.failing_verdict(),
                bench_helpers.verdict(overall=None),
                GraderError("grader down"),
            ],
            (0, 2),
        ),
        (
            [
                bench_helpers.passing_verdict(),
                bench_helpers.verdict(overall=None),
            ],
            (1, 1),
        ),
    ],
)
def test_an_undecided_probe_counts_as_unknown(
    tmp_path: Path,
    probes: list[GraderVerdict | Exception],
    expected: tuple[int, int],
) -> None:
    # Catches: a recheck the grader could not decide counting as a clean
    # "no false rejection", or voiding the whole measurement.
    record = _run_probed(tmp_path, probes)
    assert record.outcome == "pass"
    assert (
        record.false_rejections,
        record.false_rejection_unknown,
    ) == expected


def test_a_label_measured_with_the_other_arm_is_reported(
    tmp_path: Path,
) -> None:
    # Catches: a label reused for the other final check reading as if
    # every run used the requested one.
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 3)
    for key, arm in zip(keys, ["mcp", "mcp", "sandbox"]):
        record = bench_helpers.make_record(
            final_check=arm, task_id=key.task_id
        )
        write_record(record, key.dir_under(cfg.artifacts_dir) / "result.json")
    assert bench_runner.arm_mismatches(cfg) == {"mcp": 2}
    other = bench_helpers.make_cfg(tmp_path, final_check="mcp")
    assert bench_runner.arm_mismatches(other) == {"sandbox": 1}


def test_a_raising_classification_becomes_infra_and_the_batch_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a classification failure on a successful run escaping
    # run_batch and aborting the batch instead of becoming that run's
    # infra record.
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 2)
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        }
    )
    real = bench_runner.classify

    def raising(facts: bench_runner.RunFacts) -> tuple[str, str]:
        if facts.interrupted:
            return real(facts)
        raise RuntimeError("boom")

    monkeypatch.setattr(bench_runner, "classify", raising)
    result = run_batch(
        cfg, keys, grader=grader, agent=agent, sleep=lambda _s: None
    )
    assert result.exit_code == 1
    assert [record.outcome for record in result.records] == ["infra", "infra"]
    for key in keys:
        run_dir = key.dir_under(cfg.artifacts_dir)
        record = load_record(run_dir / "result.json")
        assert record.outcome == "infra"
        assert record.detail == "harness error: RuntimeError: boom"
    events = [
        json.loads(line)
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == [
        "start",
        "finish",
        "start",
        "finish",
    ]
    starts = [event for event in events if event["event"] == "start"]
    finishes = [event for event in events if event["event"] == "finish"]
    assert [event["run_id"] for event in starts] == [
        key.run_id for key in keys
    ]
    assert [event["run_id"] for event in finishes] == [
        key.run_id for key in keys
    ]


def test_a_raising_classification_on_an_interrupt_still_records_and_reraises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a classification failure inside an interrupt handler
    # escaping run_one after the ledger start, leaving the run
    # budget-charged with no result.json.
    cfg = bench_helpers.make_cfg(tmp_path)
    keys = plan_batch(cfg, [1], 6)
    agent = bench_helpers.make_fake_agent(errors={11: KeyboardInterrupt()})

    def raising(facts: bench_runner.RunFacts) -> tuple[str, str]:
        raise RuntimeError("boom")

    monkeypatch.setattr(bench_runner, "classify", raising)
    with pytest.raises(KeyboardInterrupt):
        run_batch(cfg, keys, grader=bench_helpers.FakeGrader(), agent=agent)
    record = load_record(keys[0].dir_under(cfg.artifacts_dir) / "result.json")
    assert record.outcome == "infra"
    assert record.detail == "harness error: RuntimeError: boom"
    events = [
        json.loads(line)
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == ["start", "finish"]
    assert events[0]["run_id"] == record.run_id
    assert events[1]["run_id"] == record.run_id
