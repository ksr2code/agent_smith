"""Shared fakes for the bench harness tests."""

import json
from typing import Any

from benchmarks.records import RunRecord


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


def solution_json(**overrides: Any) -> str:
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
    return json.dumps(fields)
