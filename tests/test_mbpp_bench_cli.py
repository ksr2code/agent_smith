"""The bench CLI: run gating, report/compare output, ledger and preflight."""

import json
from pathlib import Path
from typing import Any

import bench_helpers
import pytest

from benchmarks import mbpp_bench
from benchmarks.moulinette import GraderError
from benchmarks.records import append_event, runs_used, write_record


def _layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A fake grader dir the CLI's own resolution accepts, plus paths."""
    cfg = bench_helpers.make_cfg(tmp_path)
    root = cfg.moulinette
    (root / "pyproject.toml").touch()
    (root / "moulinette" / "__main__.py").touch()
    data = root / "moulinette" / "mbpp" / "data" / "sanitized_tasks.json"
    tasks = json.loads(data.read_text(encoding="utf-8"))
    for task in tasks:
        task["code"] = "def add(a, b):\n    return a + b"
    data.write_text(json.dumps(tasks), encoding="utf-8")
    return root, cfg.artifacts_dir, cfg.devlog_path


def _all_solutions() -> dict[int, tuple[int, bool, dict[str, Any] | None]]:
    return {
        task_id: (
            0,
            False,
            bench_helpers.solution_dict(success=True, task_id=str(task_id)),
        )
        for task_id in range(11, 17)
    }


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    fake: bench_helpers.FakeGrader,
    captured: dict[str, Any],
    solutions: dict[int, tuple[int, bool, dict[str, Any] | None]]
    | None = None,
) -> None:
    monkeypatch.setattr(mbpp_bench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(
        mbpp_bench, "git_state", lambda repo: ("abc1234def", False)
    )

    def capture(cfg: Any) -> Any:
        captured["cfg"] = cfg
        agent = bench_helpers.make_fake_agent(solutions=solutions)
        captured["agent"] = agent
        return agent

    monkeypatch.setattr(mbpp_bench, "agent_command_for", capture)


def _run_argv(root: Path, art: Path, devlog: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--label",
        "L",
        "--split",
        "train",
        "--seeds",
        "1",
        "--n-tasks",
        "2",
        "--model",
        "m",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
        "--devlog",
        str(devlog),
        "--pause",
        "0",
        "--provider-cooldown",
        "0",
        *extra,
    ]


def test_run_refuses_over_budget_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    for used in range(120):
        append_event(art / "ledger.jsonl", {"event": "start", "run_id": used})
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 2
    assert "exceeds" in capsys.readouterr().err
    assert captured["agent"].calls == []


def test_run_refuses_a_dirty_test_split_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    monkeypatch.setattr(
        mbpp_bench, "git_state", lambda repo: ("abc1234def", True)
    )
    argv = _run_argv(root, art, devlog, "--split", "test")
    assert mbpp_bench.main(argv) == 2
    assert "--allow-dirty" in capsys.readouterr().err
    assert captured["agent"].calls == []


def test_run_passes_the_arm_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    argv = _run_argv(root, art, devlog, "--final-check", "mcp")
    assert mbpp_bench.main(argv) == 0
    assert captured["cfg"].agent_timeout_s == 150.0
    assert captured["cfg"].final_check == "mcp"


def test_run_exit_code_follows_the_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 0
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("L/")]
    assert len(lines) == 2
    for line in lines:
        assert " pass " in line
    assert "Batch: 2 runs, 2 passed, 0 failed" in out

    failing = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.failing_verdict()}
    )
    captured.clear()
    _patch(monkeypatch, failing, captured, _all_solutions())
    argv = _run_argv(root, art, devlog, "--label", "L2", "--n-tasks", "1")
    assert mbpp_bench.main(argv) == 1
    out = capsys.readouterr().out
    assert " logic " in out
    assert "Batch: 1 runs, 0 passed, 1 failed" in out


def test_report_prints_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, _ = _layout(tmp_path)
    record = bench_helpers.make_record(label="L")
    write_record(
        record, art / "L" / "train-1" / "runs" / "m" / "11" / "result.json"
    )
    out_path = tmp_path / "s.json"
    argv = [
        "report",
        "--label",
        "L",
        "--artifacts-dir",
        str(art),
        "--out",
        str(out_path),
    ]
    assert mbpp_bench.main(argv) == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["label"] == "L"
    assert data["runs"] == 1
    assert "# Bench report — L" in capsys.readouterr().out


def test_compare_and_sync(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, devlog = _layout(tmp_path)
    for label in ("A", "B"):
        record = bench_helpers.make_record(label=label)
        write_record(
            record,
            art / label / "train-1" / "runs" / "m" / "11" / "result.json",
        )
    argv = ["compare", "--a", "A", "--b", "B", "--artifacts-dir", str(art)]
    assert mbpp_bench.main(argv) == 0
    assert "# Bench comparison — A vs B" in capsys.readouterr().out

    argv = ["sync", "--artifacts-dir", str(art), "--devlog", str(devlog)]
    assert mbpp_bench.main(argv) == 0
    assert "sync: 2" in capsys.readouterr().out
    text = devlog.read_text(encoding="utf-8")
    assert "A/train-1/m/11" in text and "B/train-1/m/11" in text

    assert mbpp_bench.main(argv) == 0
    assert "sync: 0" in capsys.readouterr().out


def test_ledger_reports_and_adds_manual_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, _ = _layout(tmp_path)
    argv = ["ledger", "--artifacts-dir", str(art)]
    assert mbpp_bench.main(argv) == 0
    assert "ledger: 0/120 used, 120 remaining" in capsys.readouterr().out

    argv = [
        "ledger",
        "--artifacts-dir",
        str(art),
        "--add-manual",
        "1",
        "--note",
        "quickstart",
    ]
    assert mbpp_bench.main(argv) == 0
    assert runs_used(art / "ledger.jsonl") == 1
    line = (art / "ledger.jsonl").read_text(encoding="utf-8").strip()
    assert '"n": 1' in line and "quickstart" in line

    argv = ["ledger", "--artifacts-dir", str(art)]
    assert mbpp_bench.main(argv) == 0
    assert "ledger: 1/120 used, 119 remaining" in capsys.readouterr().out


class _DeadDaemon(bench_helpers.FakeGrader):
    def ping(self) -> None:
        raise GraderError("daemon down")


def _patch_preflight(
    monkeypatch: pytest.MonkeyPatch, fake: bench_helpers.FakeGrader
) -> None:
    monkeypatch.setattr(mbpp_bench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(
        mbpp_bench, "git_state", lambda repo: ("abc1234def", False)
    )
    monkeypatch.setattr(
        mbpp_bench,
        "agent_cli_help",
        lambda repo: (0, "usage: python -m agent_mbpp --final-check ..."),
    )
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-value-for-set-detection")


def test_preflight_prints_one_line_per_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    passing = bench_helpers.verdict(
        returncode=0,
        overall=True,
        correctness=True,
        output="Overall: PASSED",
    )
    results = {"solution.json": passing}
    _patch_preflight(
        monkeypatch, bench_helpers.FakeGrader(validate_results=dict(results))
    )
    argv = [
        "preflight",
        "--model",
        "gemini-3.5-flash-lite",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
        "--devlog",
        str(devlog),
    ]
    assert mbpp_bench.main(argv) == 0
    out = capsys.readouterr().out
    prefixes = (
        "grader dir:",
        "docker daemon:",
        "dataset:",
        "model keys:",
        "agent cli:",
        "git state:",
        "budget:",
        "grader check:",
    )
    for prefix in prefixes:
        lines = [line for line in out.splitlines() if line.startswith(prefix)]
        assert len(lines) == 1 and "OK" in lines[0], (prefix, out)
    keys_line = next(
        line for line in out.splitlines() if line.startswith("model keys:")
    )
    assert "GOOGLE_API_KEY set" in keys_line
    assert "GOOGLE_API_KEY_2 unset" in keys_line
    assert "dummy-value" not in out
    assert "grader check: OK Overall: PASSED" in out
    assert (art / "preflight" / "task.json").is_file()
    assert (art / "preflight" / "solution.json").is_file()

    _patch_preflight(monkeypatch, _DeadDaemon(validate_results=dict(results)))
    assert mbpp_bench.main(argv) == 1
    out = capsys.readouterr().out
    daemon = next(
        line for line in out.splitlines() if line.startswith("docker daemon:")
    )
    assert daemon.startswith("docker daemon: FAIL")


def _fake_grader(passing: bool = True) -> bench_helpers.FakeGrader:
    verdict = (
        bench_helpers.passing_verdict()
        if passing
        else bench_helpers.failing_verdict()
    )
    return bench_helpers.FakeGrader(
        validate_results={"solution.json": verdict}
    )
