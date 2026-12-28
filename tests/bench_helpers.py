"""Shared fakes for the bench harness tests."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.moulinette import GraderError, GraderVerdict
from benchmarks.records import RunKey, RunRecord
from benchmarks.runner import AgentCommand, AgentOutcome, BenchConfig


def make_record(**overrides: Any) -> RunRecord:
    fields: dict[str, Any] = {
        "label": "L",
        "split": "train",
        "seed": 1,
        "task_id": 11,
        "model": "m",
        "final_check": "sandbox",
        "commit": "abc1234def",
        "dirty": False,
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:01:00+00:00",
        "outcome": "pass",
        "detail": "",
        "grader": "PASSED",
        "grader_correctness": True,
        "grader_metrics_valid": True,
        "grader_errors": [],
        "claimed": True,
        "agent_error": None,
        "iterations": 3,
        "requests": 4,
        "input_tokens": 120,
        "output_tokens": 40,
        "retries": 1,
        "agent_time_seconds": 9.0,
        "wall_seconds": 11.5,
        "exit_code": 0,
        "timed_out": False,
        "final_checks": 3,
        "final_rejections": 1,
        "final_infra_failures": 0,
        "final_check_ms": [10, 20, 30],
        "false_rejections": 0,
        "agent_args": [],
        "dataset_digest": "deadbeefdeadbeef",
    }
    fields.update(overrides)
    return RunRecord(**fields)


def solution_dict(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "task_id": "11",
        "benchmark": "mbpp",
        "success": False,
        "solution": "def add(a, b):\n    return a + b",
        "iterations": 2,
        "total_requests": 3,
        "total_input_tokens": 120,
        "total_output_tokens": 40,
        "total_time_seconds": 9.0,
        "error": None,
    }
    fields.update(overrides)
    return fields


def verdict(**overrides: Any) -> GraderVerdict:
    fields: dict[str, Any] = {
        "returncode": 1,
        "overall": False,
        "correctness": False,
        "metrics_valid": True,
        "errors": (),
        "infra_detail": None,
        "timed_out": False,
        "output": "",
    }
    fields.update(overrides)
    return GraderVerdict(**fields)


def passing_verdict() -> GraderVerdict:
    return verdict(returncode=0, overall=True, correctness=True)


def failing_verdict() -> GraderVerdict:
    return verdict()


@dataclass
class ValidateCall:
    benchmark: str
    task_file: Path
    solution_file: Path
    skip_metrics: bool
    log_to: Path | None


class FakeGrader:
    """Scriptable Grader stand-in.

    dump raises GraderError for task ids in dump_error, else writes a
    minimal task file. validate looks its verdict up in
    validate_results by the solution file's absolute path first, then
    by its basename; a scripted Exception is raised.
    """

    def __init__(
        self,
        dump_error: dict[int, str] | None = None,
        validate_results: dict[str, GraderVerdict | Exception] | None = None,
    ) -> None:
        self.dump_error = dict(dump_error or {})
        self.validate_results = dict(validate_results or {})
        self.dump_calls: list[tuple[str, int, Path]] = []
        self.validate_calls: list[ValidateCall] = []

    def dump(self, benchmark: str, task_id: int, output: Path) -> None:
        self.dump_calls.append((benchmark, task_id, output))
        if task_id in self.dump_error:
            raise GraderError(self.dump_error[task_id])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({"task_id": task_id, "split": "train"}),
            encoding="utf-8",
        )

    def validate(
        self,
        benchmark: str,
        task_file: Path,
        solution_file: Path,
        *,
        skip_metrics: bool = False,
        log_to: Path | None = None,
    ) -> GraderVerdict:
        self.validate_calls.append(
            ValidateCall(
                benchmark, task_file, solution_file, skip_metrics, log_to
            )
        )
        scripted = self.validate_results.get(
            str(solution_file), self.validate_results.get(solution_file.name)
        )
        if scripted is None:
            raise AssertionError(f"no scripted verdict for {solution_file}")
        if isinstance(scripted, Exception):
            raise scripted
        return scripted

    def ping(self) -> None:
        return None


def make_cfg(tmp_path: Path, **overrides: Any) -> BenchConfig:
    root = tmp_path / "grader"
    data_dir = root / "moulinette" / "mbpp" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        {"task_id": task_id, "split": "train"}
        for task_id in (11, 12, 13, 14, 15, 16)
    ] + [{"task_id": task_id, "split": "test"} for task_id in (21, 22)]
    (data_dir / "sanitized_tasks.json").write_text(
        json.dumps(tasks), encoding="utf-8"
    )
    fields: dict[str, Any] = {
        "repo_root": tmp_path,
        "artifacts_dir": tmp_path / "artifacts",
        "devlog_path": tmp_path / "devlog.md",
        "moulinette": root,
        "label": "L",
        "split": "train",
        "model": "m",
    }
    fields.update(overrides)
    return BenchConfig(**fields)


def make_fake_agent(
    solutions: dict[int, tuple[int, bool, dict[str, Any] | None]]
    | None = None,
    final_checks: dict[int, dict[str, Any]] | None = None,
    errors: dict[int, Exception] | None = None,
    wall_seconds: float = 1.5,
) -> AgentCommand:
    """An AgentCommand fake; solutions maps task_id -> (exit, timed_out,
    solution dict) and final_checks maps task_id -> sidecar dict."""
    calls: list[int] = []

    def agent(
        key: RunKey, task_file: Path, solution_file: Path, run_dir: Path
    ) -> AgentOutcome:
        calls.append(key.task_id)
        error = (errors or {}).get(key.task_id)
        if error is not None:
            raise error
        exit_code, timed_out, solution = (solutions or {}).get(
            key.task_id, (0, False, None)
        )
        if solution is not None:
            solution_file.write_text(json.dumps(solution), encoding="utf-8")
        sidecar = (final_checks or {}).get(key.task_id)
        if sidecar is not None:
            (run_dir / "final_check.json").write_text(
                json.dumps(sidecar), encoding="utf-8"
            )
        return AgentOutcome(exit_code, timed_out, wall_seconds)

    agent.calls = calls
    return agent
