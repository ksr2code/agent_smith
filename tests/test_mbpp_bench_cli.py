"""The bench CLI: run gating, report/compare output, ledger and preflight."""

import json
from pathlib import Path
from typing import Any

import bench_helpers
import pytest

from benchmarks import mbpp_bench
from benchmarks import records as bench_records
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
    tasks.append({"task_id": 5, "split": "fewshot"})
    for task in tasks:
        task["code"] = "def add(a, b):\n    return a + b"
    data.write_text(json.dumps(tasks), encoding="utf-8")
    return root, cfg.artifacts_dir, cfg.devlog_path


def _bare_root(tmp_path: Path) -> Path:
    """A grader dir that resolves but holds no dataset."""
    root = tmp_path / "bare-grader"
    (root / "moulinette").mkdir(parents=True)
    (root / "pyproject.toml").touch()
    (root / "moulinette" / "__main__.py").touch()
    return root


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
        "gemini-3.5-flash-lite",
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


def _set_dummy_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-set-detection")
    monkeypatch.delenv("GOOGLE_API_KEY_2", raising=False)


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
    _set_dummy_key(monkeypatch)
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
    _set_dummy_key(monkeypatch)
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
    _set_dummy_key(monkeypatch)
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
    _set_dummy_key(monkeypatch)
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


def test_ledger_refuses_zero_manual_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, _ = _layout(tmp_path)
    append_event(art / "ledger.jsonl", {"event": "start", "run_id": "x"})
    before = (art / "ledger.jsonl").read_text(encoding="utf-8")
    argv = ["ledger", "--artifacts-dir", str(art), "--add-manual", "0"]
    assert mbpp_bench.main(argv) == 2
    assert "--add-manual" in capsys.readouterr().err
    assert (art / "ledger.jsonl").read_text(encoding="utf-8") == before


def test_ledger_refuses_negative_manual_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, _ = _layout(tmp_path)
    append_event(art / "ledger.jsonl", {"event": "start", "run_id": "x"})
    before = (art / "ledger.jsonl").read_text(encoding="utf-8")
    argv = ["ledger", "--artifacts-dir", str(art), "--add-manual", "-1"]
    assert mbpp_bench.main(argv) == 2
    assert "--add-manual" in capsys.readouterr().err
    assert (art / "ledger.jsonl").read_text(encoding="utf-8") == before


def test_run_interrupt_exits_130_with_a_stderr_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    _set_dummy_key(monkeypatch)

    def interrupt(cfg: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(mbpp_bench, "agent_command_for", interrupt)
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 130
    assert "interrupted" in capsys.readouterr().err
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_a_missing_grader_dir_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, devlog = _layout(tmp_path)
    absent = tmp_path / "nowhere"
    assert mbpp_bench.main(_run_argv(absent, art, devlog)) == 2
    assert "no moulinette grader" in capsys.readouterr().err
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_an_unknown_split_with_the_splits_listed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    argv = _run_argv(root, art, devlog, "--split", "nope")
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert "'nope'" in err and "dataset has" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_zero_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    argv = _run_argv(root, art, devlog, "--n-tasks", "0")
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert "--n-tasks" in err and "1" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_more_tasks_than_the_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    argv = _run_argv(root, art, devlog, "--n-tasks", "99")
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert "--n-tasks" in err and "6" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_an_unknown_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    argv = _run_argv(root, art, devlog, "--model", "no-such-model")
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert "'no-such-model'" in err and "models.json" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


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


PREFLIGHT_PREFIXES = (
    "grader dir:",
    "docker daemon:",
    "dataset:",
    "model keys:",
    "agent cli:",
    "git state:",
    "budget:",
    "grader check:",
)


def _preflight(
    capsys: pytest.CaptureFixture[str],
    root: Path,
    art: Path,
    devlog: Path,
    *extra: str,
) -> tuple[int, dict[str, str]]:
    argv = [
        "preflight",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
        "--devlog",
        str(devlog),
        *extra,
    ]
    code = mbpp_bench.main(argv)
    lines: dict[str, str] = {}
    for line in capsys.readouterr().out.splitlines():
        for prefix in PREFLIGHT_PREFIXES:
            if line.startswith(prefix):
                assert prefix not in lines, f"duplicate line for {prefix}"
                lines[prefix] = line
    return code, lines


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
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 0
    assert len(lines) == len(PREFLIGHT_PREFIXES)
    for prefix in PREFLIGHT_PREFIXES:
        assert "OK" in lines[prefix], (prefix, lines)
    assert "fewshot=1" in lines["dataset:"]
    keys_line = lines["model keys:"]
    assert "GOOGLE_API_KEY set" in keys_line
    assert "GOOGLE_API_KEY_2 unset" in keys_line
    assert "dummy-value" not in " ".join(lines.values())
    assert lines["grader check:"] == "grader check: OK Overall: PASSED"
    assert (art / "preflight" / "task.json").is_file()
    assert (art / "preflight" / "solution.json").is_file()

    _patch_preflight(monkeypatch, _DeadDaemon(validate_results=dict(results)))
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 1
    assert lines["docker daemon:"].startswith("docker daemon: FAIL")


def test_preflight_fails_when_the_grader_dir_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, art, devlog = _layout(tmp_path)
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    _patch_preflight(monkeypatch, bench_helpers.FakeGrader())
    code, lines = _preflight(capsys, incomplete, art, devlog)
    assert code == 1
    assert lines["grader dir:"].startswith("grader dir: FAIL")
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_the_dataset_is_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _bare_root(tmp_path)
    _, art, devlog = _layout(tmp_path)
    _patch_preflight(monkeypatch, bench_helpers.FakeGrader())
    code, lines = _preflight(capsys, root, art, devlog)
    assert code == 1
    assert lines["dataset:"].startswith("dataset: FAIL")
    assert "cannot read the dataset" in lines["dataset:"]
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_the_model_is_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    passing = bench_helpers.passing_verdict()
    _patch_preflight(
        monkeypatch,
        bench_helpers.FakeGrader(validate_results={"solution.json": passing}),
    )
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "no-such-model"
    )
    assert code == 1
    assert "no-such-model not in models.json" in lines["model keys:"]
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_models_json_is_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    passing = bench_helpers.passing_verdict()
    _patch_preflight(
        monkeypatch,
        bench_helpers.FakeGrader(validate_results={"solution.json": passing}),
    )

    def refuse(repo: Path) -> dict[str, Any]:
        raise OSError("permission denied")

    monkeypatch.setattr(mbpp_bench, "_models_config", refuse)
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 1
    assert "cannot read models.json" in lines["model keys:"]
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_the_agent_cli_check_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    passing = bench_helpers.passing_verdict()
    _patch_preflight(
        monkeypatch,
        bench_helpers.FakeGrader(validate_results={"solution.json": passing}),
    )
    monkeypatch.setattr(mbpp_bench, "agent_cli_help", lambda repo: (1, ""))
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 1
    assert (
        lines["agent cli:"]
        == "agent cli: FAIL python -m agent_mbpp --help exits 1"
    )
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_the_grader_check_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    _patch_preflight(
        monkeypatch, bench_helpers.FakeGrader(dump_error={11: "boom"})
    )
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 1
    assert lines["grader check:"].startswith("grader check: FAIL")
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_the_grader_check_verdict_is_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    failing = bench_helpers.failing_verdict()
    _patch_preflight(
        monkeypatch,
        bench_helpers.FakeGrader(validate_results={"solution.json": failing}),
    )
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 1
    assert lines["grader check:"] == "grader check: FAIL Overall: FAILED"
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def _fake_grader(passing: bool = True) -> bench_helpers.FakeGrader:
    verdict = (
        bench_helpers.passing_verdict()
        if passing
        else bench_helpers.failing_verdict()
    )
    return bench_helpers.FakeGrader(
        validate_results={"solution.json": verdict}
    )


def test_run_requires_a_resolvable_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY_2", raising=False)
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 2
    err = capsys.readouterr().err
    assert "no API key for model 'gemini-3.5-flash-lite'" in err
    assert "GOOGLE_API_KEY, GOOGLE_API_KEY_2" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_only_all_empty_key_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "")
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 2
    assert "no API key" in capsys.readouterr().err
    assert "cfg" not in captured
    monkeypatch.setenv("GOOGLE_API_KEY_2", "dummy-second-key")
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 0
    assert "Batch: 2 runs" in capsys.readouterr().out


def test_run_refuses_a_missing_config_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    _set_dummy_key(monkeypatch)
    argv = _run_argv(
        root, art, devlog, "--config", str(tmp_path / "nope.json")
    )
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    assert "nope.json" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_a_malformed_config_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    _set_dummy_key(monkeypatch)
    config = tmp_path / "broken.json"
    config.write_text("{not json", encoding="utf-8")
    argv = _run_argv(root, art, devlog, "--config", str(config))
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    assert "cannot read the models config" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_run_refuses_a_malformed_dataset_with_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    data = root / "moulinette" / "mbpp" / "data" / "sanitized_tasks.json"
    data.write_text(json.dumps([{"task_id": 5}]), encoding="utf-8")
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    _set_dummy_key(monkeypatch)
    assert mbpp_bench.main(_run_argv(root, art, devlog)) == 2
    err = capsys.readouterr().err
    assert "cannot read the dataset" in err
    assert "cfg" not in captured
    assert not (art / "ledger.jsonl").exists()


def test_preflight_fails_when_the_dataset_is_malformed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    data = root / "moulinette" / "mbpp" / "data" / "sanitized_tasks.json"
    data.write_text(json.dumps([{"task_id": 5}]), encoding="utf-8")
    _patch_preflight(monkeypatch, bench_helpers.FakeGrader())
    code, lines = _preflight(capsys, root, art, devlog)
    assert code == 1
    assert lines["dataset:"].startswith("dataset: FAIL")
    assert "cannot read the dataset" in lines["dataset:"]
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_preflight_fails_when_no_model_key_is_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, art, devlog = _layout(tmp_path)
    passing = bench_helpers.passing_verdict()
    _patch_preflight(
        monkeypatch,
        bench_helpers.FakeGrader(validate_results={"solution.json": passing}),
    )
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY_2", raising=False)
    code, lines = _preflight(
        capsys, root, art, devlog, "--model", "gemini-3.5-flash-lite"
    )
    assert code == 1
    assert lines["model keys:"].startswith("model keys: FAIL")
    assert "GOOGLE_API_KEY unset" in lines["model keys:"]
    assert "GOOGLE_API_KEY_2 unset" in lines["model keys:"]
    assert len(lines) == len(PREFLIGHT_PREFIXES)


def test_ledger_manual_event_waits_for_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Catches: a manual event written while a batch holds the ledger.
    art = tmp_path / "artifacts"
    argv = ["ledger", "--artifacts-dir", str(art), "--add-manual", "2"]
    with bench_records.batch_lock(art):
        assert mbpp_bench.main(argv) == 2
    lock = art / ".batch.lock"
    assert capsys.readouterr().err == (
        f"error: another batch or ledger update holds {lock}; "
        "one at a time per artifacts directory\n"
    )
    assert not (art / "ledger.jsonl").exists()
    assert mbpp_bench.main(argv) == 0
    assert runs_used(art / "ledger.jsonl") == 2


def test_run_waits_for_the_lock_and_spends_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a second batch on one artifacts directory running its
    # agent while the first is active.
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    _set_dummy_key(monkeypatch)
    with bench_records.batch_lock(art):
        assert mbpp_bench.main(_run_argv(root, art, devlog)) == 2
    lock = art / ".batch.lock"
    assert capsys.readouterr().err == (
        f"error: another batch or ledger update holds {lock}; "
        "one at a time per artifacts directory\n"
    )
    assert captured["agent"].calls == []
    assert not (art / "ledger.jsonl").exists()


def test_run_warns_when_the_label_held_the_other_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catches: a label reused for the other final check ending in
    # silence with nothing re-run.
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    _set_dummy_key(monkeypatch)
    argv = _run_argv(root, art, devlog)
    assert mbpp_bench.main(argv) == 0
    assert len(captured["agent"].calls) == 2
    captured.clear()
    before = sorted(path.read_bytes() for path in art.rglob("result.json"))

    assert mbpp_bench.main([*argv, "--final-check", "mcp"]) == 0
    err = capsys.readouterr().err
    assert err.count("warning: 2 completed run(s) under label 'L'") == 1
    assert "were measured with final check 'sandbox'; this batch asked" in err
    assert "a different arm needs a different label." in err
    assert captured["agent"].calls == []
    after = sorted(path.read_bytes() for path in art.rglob("result.json"))
    assert after == before
