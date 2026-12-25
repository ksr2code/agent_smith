"""Characterization fences: golden fixtures of today's bench behaviour."""

import os
from pathlib import Path
from typing import Any

import bench_helpers
import pytest
from test_mbpp_bench_cli import (
    PREFLIGHT_PREFIXES,
    _all_solutions,
    _fake_grader,
    _layout,
    _patch,
    _patch_preflight,
    _run_argv,
    _set_dummy_key,
)

from benchmarks import mbpp_bench
from benchmarks.records import (
    RunKey,
    append_devlog_rows,
    append_event,
    iter_records,
    runs_used,
    write_record,
)
from benchmarks.report import render_summary, summarize

FIXTURES = Path(__file__).parent / "fixtures" / "bench_golden"
GENERATE = os.environ.get("BENCH_GOLDEN_GENERATE") == "1"


def _golden(name: str, text: str) -> str:
    if GENERATE:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        (FIXTURES / name).write_text(text, encoding="utf-8")
    return (FIXTURES / name).read_text(encoding="utf-8")


def _golden_bytes(name: str, data: bytes) -> bytes:
    if GENERATE:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        (FIXTURES / name).write_bytes(data)
    return (FIXTURES / name).read_bytes()


def _golden_records(label: str = "L") -> list:
    return [
        bench_helpers.make_record(
            label=label,
            task_id=11,
            outcome="pass",
            wall_seconds=11.5,
            input_tokens=120,
            output_tokens=40,
            requests=4,
        ),
        bench_helpers.make_record(
            label=label,
            task_id=12,
            outcome="logic",
            detail="AssertionError: assert 1 == 2",
            grader="FAILED",
            grader_correctness=False,
            claimed=True,
            wall_seconds=12.5,
            input_tokens=130,
            output_tokens=50,
            requests=5,
        ),
        bench_helpers.make_record(
            label=label,
            task_id=13,
            outcome="budget",
            detail="Budget exhausted: 40 of 40 output tokens",
            grader="FAILED",
            claimed=False,
            agent_error="Budget exhausted: 40 of 40 output tokens",
            wall_seconds=13.5,
            input_tokens=140,
            output_tokens=40,
            requests=6,
        ),
        bench_helpers.make_record(
            label=label,
            task_id=14,
            outcome="infra",
            detail="validate did not produce a verdict: docker daemon down",
            grader="NONE",
            grader_correctness=None,
            grader_metrics_valid=None,
            claimed=None,
            iterations=None,
            requests=None,
            input_tokens=None,
            output_tokens=None,
            retries=None,
            agent_time_seconds=None,
            wall_seconds=0.5,
            exit_code=None,
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
    ]


def _golden_b_records() -> list:
    return [
        bench_helpers.make_record(label="B", task_id=11, outcome="pass"),
        bench_helpers.make_record(label="B", task_id=12, outcome="pass"),
        bench_helpers.make_record(label="B", task_id=15, outcome="pass"),
    ]


def _store(art: Path, records: list) -> None:
    for record in records:
        key = RunKey(
            record.label,
            record.split,
            record.seed,
            record.task_id,
            record.model,
        )
        write_record(record, key.dir_under(art) / "result.json")


def _golden_tree(tmp_path: Path) -> Path:
    art = tmp_path / "artifacts"
    _store(art, _golden_records("A"))
    _store(art, _golden_b_records())
    return art


def _patched_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> tuple[Path, dict[str, Any], list[str]]:
    root, art, devlog = _layout(tmp_path)
    captured: dict[str, Any] = {}
    _patch(monkeypatch, _fake_grader(), captured, _all_solutions())
    return art, captured, _run_argv(root, art, devlog, *extra)


def _pinned_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    *extra: str,
) -> None:
    art, _, argv = _patched_run(tmp_path, monkeypatch, *extra)
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert err == _golden(name, err)
    assert not (art / "ledger.jsonl").exists()


def _models_config_raising(error: Exception) -> Any:
    def refuse(repo: Path) -> dict[str, Any]:
        raise error

    return refuse


@pytest.mark.parametrize(
    "name, argv",
    [
        ("help_main.txt", ["--help"]),
        ("help_run.txt", ["run", "--help"]),
        ("help_report.txt", ["report", "--help"]),
        ("help_compare.txt", ["compare", "--help"]),
        ("help_sync.txt", ["sync", "--help"]),
        ("help_ledger.txt", ["ledger", "--help"]),
        ("help_preflight.txt", ["preflight", "--help"]),
    ],
)
def test_help_text_is_pinned(
    name: str,
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit) as exc:
        mbpp_bench.main(argv)
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out == _golden(name, out)


def test_usage_errors_are_pinned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit) as exc:
        mbpp_bench.main([])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err == _golden("usage_no_command.txt", err)
    with pytest.raises(SystemExit) as exc:
        mbpp_bench.main(["bogus"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err == _golden("usage_unknown_verb.txt", err)


def test_record_and_devlog_bytes_are_pinned(tmp_path: Path) -> None:
    record = bench_helpers.make_record()
    record_path = tmp_path / "result.json"
    write_record(record, record_path)
    data = record_path.read_bytes()
    assert data == _golden_bytes("result.json", data)
    devlog = tmp_path / "devlog.md"
    append_devlog_rows(devlog, [record])
    text = devlog.read_text(encoding="utf-8")
    assert text == _golden("devlog_one_row.md", text)


def test_report_and_compare_are_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    art = _golden_tree(tmp_path)
    out = tmp_path / "report.json"
    argv = [
        "report",
        "--label",
        "A",
        "--artifacts-dir",
        str(art),
        "--out",
        str(out),
    ]
    assert mbpp_bench.main(argv) == 0
    text = capsys.readouterr().out
    assert text == _golden("report_text.txt", text)
    data = out.read_bytes()
    assert data == _golden_bytes("report_json.json", data)
    out = tmp_path / "compare.json"
    argv = [
        "compare",
        "--a",
        "A",
        "--b",
        "B",
        "--artifacts-dir",
        str(art),
        "--out",
        str(out),
    ]
    assert mbpp_bench.main(argv) == 0
    text = capsys.readouterr().out
    assert text == _golden("compare_text.txt", text)
    data = out.read_bytes()
    assert data == _golden_bytes("compare_json.json", data)


def test_empty_label_report_and_missing_label_compare_are_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    art = _golden_tree(tmp_path)
    argv = ["report", "--label", "empty-label", "--artifacts-dir", str(art)]
    assert mbpp_bench.main(argv) == 0
    text = capsys.readouterr().out
    assert text == _golden("report_empty_label.txt", text)
    argv = [
        "compare",
        "--a",
        "A",
        "--b",
        "missing-label",
        "--artifacts-dir",
        str(art),
    ]
    assert mbpp_bench.main(argv) == 0
    text = capsys.readouterr().out
    assert text == _golden("compare_missing_label.txt", text)


def test_refusal_unknown_split_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _pinned_refusal(
        tmp_path,
        monkeypatch,
        capsys,
        "refusal_unknown_split.txt",
        "--split",
        "nope",
    )


def test_refusal_n_tasks_zero_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _pinned_refusal(
        tmp_path,
        monkeypatch,
        capsys,
        "refusal_n_tasks_zero.txt",
        "--n-tasks",
        "0",
    )


def test_refusal_n_tasks_over_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _pinned_refusal(
        tmp_path,
        monkeypatch,
        capsys,
        "refusal_n_tasks_over.txt",
        "--n-tasks",
        "99",
    )


def test_refusal_unknown_model_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _pinned_refusal(
        tmp_path,
        monkeypatch,
        capsys,
        "refusal_unknown_model.txt",
        "--model",
        "no-such-model",
    )


def test_refusal_models_json_unreadable_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        mbpp_bench,
        "_models_config",
        _models_config_raising(OSError("permission denied")),
    )
    _pinned_refusal(
        tmp_path, monkeypatch, capsys, "refusal_models_json_unreadable.txt"
    )


def test_refusal_models_json_not_object_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        mbpp_bench,
        "_models_config",
        _models_config_raising(
            TypeError("models.json must hold a JSON object")
        ),
    )
    _pinned_refusal(
        tmp_path, monkeypatch, capsys, "refusal_models_json_not_object.txt"
    )


def test_refusal_models_json_malformed_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        mbpp_bench,
        "_models_config",
        _models_config_raising(
            ValueError("Expecting value: line 1 column 1 (char 0)")
        ),
    )
    _pinned_refusal(
        tmp_path, monkeypatch, capsys, "refusal_models_json_malformed.txt"
    )


def test_refusal_api_key_unset_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY_2", raising=False)
    _pinned_refusal(tmp_path, monkeypatch, capsys, "refusal_api_key_unset.txt")


def test_refusal_budget_exceeded_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    art, _, argv = _patched_run(tmp_path, monkeypatch)
    for used in range(120):
        append_event(art / "ledger.jsonl", {"event": "start", "run_id": used})
    _set_dummy_key(monkeypatch)
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert err == _golden("refusal_budget_exceeded.txt", err)
    assert runs_used(art / "ledger.jsonl") == 120


def test_refusal_dirty_test_split_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    art, _, argv = _patched_run(tmp_path, monkeypatch, "--split", "test")
    monkeypatch.setattr(
        mbpp_bench, "git_state", lambda repo: ("abc1234def", True)
    )
    _set_dummy_key(monkeypatch)
    assert mbpp_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert err == _golden("refusal_dirty_test_split.txt", err)
    assert not (art / "ledger.jsonl").exists()


def test_missing_grader_dir_message_is_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, devlog = _layout(tmp_path)
    absent = (tmp_path / "nowhere").resolve()
    assert mbpp_bench.main(_run_argv(absent, art, devlog)) == 2
    assert capsys.readouterr().err == (
        f"error: no moulinette grader at {absent}: it must contain "
        "pyproject.toml and moulinette/__main__.py; pass "
        "--moulinette-dir or set $MOULINETTE_DIR\n"
    )
    assert not (art / "ledger.jsonl").exists()


def test_interrupt_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    art, _, argv = _patched_run(tmp_path, monkeypatch)
    _set_dummy_key(monkeypatch)

    def interrupt(cfg: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(mbpp_bench, "agent_command_for", interrupt)
    assert mbpp_bench.main(argv) == 130
    assert capsys.readouterr().err == "interrupted\n"
    assert not (art / "ledger.jsonl").exists()


def test_per_run_line_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, argv = _patched_run(tmp_path, monkeypatch, "--n-tasks", "1")
    _set_dummy_key(monkeypatch)
    assert mbpp_bench.main(argv) == 0
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first == _golden("run_line.txt", first)


def test_sync_line_is_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, art, devlog = _layout(tmp_path)
    _store(
        art,
        [
            bench_helpers.make_record(task_id=11),
            bench_helpers.make_record(task_id=12),
        ],
    )
    argv = ["sync", "--artifacts-dir", str(art), "--devlog", str(devlog)]
    assert mbpp_bench.main(argv) == 0
    out = capsys.readouterr().out
    assert out == _golden("sync_line.txt", out)


def test_preflight_lines_are_pinned(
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
    _patch_preflight(
        monkeypatch,
        bench_helpers.FakeGrader(validate_results={"solution.json": passing}),
    )
    monkeypatch.setenv("DOCKER_HOST", "unix://fixed")
    monkeypatch.delenv("GOOGLE_API_KEY_2", raising=False)
    argv = [
        "preflight",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
        "--devlog",
        str(devlog),
        "--model",
        "gemini-3.5-flash-lite",
    ]
    assert mbpp_bench.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(PREFLIGHT_PREFIXES)
    assert lines == [
        f"grader dir: OK {root}",
        "docker daemon: OK DOCKER_HOST=unix://fixed",
        "dataset: OK fewshot=1 test=2 train=6",
        (
            "model keys: OK gemini-3.5-flash-lite via google "
            "(GOOGLE_API_KEY set, GOOGLE_API_KEY_2 unset)"
        ),
        "agent cli: OK --help exits 0, lists --final-check",
        "git state: OK commit abc1234 clean",
        "budget: OK 0/120 used, 120 remaining",
        "grader check: OK Overall: PASSED",
    ]


def test_result_json_reads_back_identically(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    record_path = scratch / "result.json"
    write_record(bench_helpers.make_record(), record_path)
    data = _golden_bytes("result.json", record_path.read_bytes())
    art = tmp_path / "artifacts"
    run_dir = art / "L" / "train-1" / "runs" / "m" / "11"
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_bytes(data)
    loaded = iter_records(art, "L")[0]
    text = render_summary(summarize([loaded]))
    assert text == _golden("report_one_record.txt", text)
    reference = tmp_path / "reference.md"
    append_devlog_rows(reference, [bench_helpers.make_record()])
    golden = _golden(
        "devlog_one_row.md", reference.read_text(encoding="utf-8")
    )
    devlog = tmp_path / "devlog.md"
    append_devlog_rows(devlog, [loaded])
    row = [
        line
        for line in devlog.read_text(encoding="utf-8").splitlines()
        if line.startswith("| L/")
    ]
    expected = [
        line for line in golden.splitlines() if line.startswith("| L/")
    ]
    assert row == expected


def test_budget_boundary_refuses_before_any_agent_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    art, captured, argv = _patched_run(
        tmp_path, monkeypatch, "--max-total-runs", "1", "--n-tasks", "1"
    )
    append_event(art / "ledger.jsonl", {"event": "start", "run_id": "x"})
    _set_dummy_key(monkeypatch)
    assert mbpp_bench.main(argv) == 2
    assert capsys.readouterr().err == (
        "error: the planned batch exceeds the budget: budget exceeded: "
        "1 used + 1 planned > 1 max (remaining 0)\n"
    )
    assert captured["agent"].calls == []
