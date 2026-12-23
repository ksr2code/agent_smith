"""The outcome taxonomy: one run's facts -> one (category, detail)."""

from typing import Any

import pytest

from benchmarks.moulinette import GraderVerdict
from benchmarks.outcomes import CATEGORIES, RunFacts, classify
from models import SolutionOutput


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


def _verdict(**overrides: Any) -> GraderVerdict:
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
    return GraderVerdict(**{**fields, **overrides})


def _facts(**overrides: Any) -> RunFacts:
    fields: dict[str, Any] = {
        "exit_code": 0,
        "timed_out": False,
        "solution": None,
        "grader": None,
    }
    return RunFacts(**{**fields, **overrides})


def _claimed(**grader_overrides: Any) -> RunFacts:
    return _facts(
        solution=_solution(success=True), grader=_verdict(**grader_overrides)
    )


def _errored(error: str) -> RunFacts:
    return _facts(solution=_solution(error=error), grader=_verdict())


CASES = [
    ("dump_failed", _facts(dump_error="disk full"), "infra", "dump failed"),
    ("interrupted", _facts(interrupted=True), "infra", "interrupted"),
    ("agent_killed", _facts(timed_out=True), "latency", None),
    ("agent_exit_1", _facts(exit_code=1, solution=_solution()), "crash", None),
    ("no_artifact", _facts(), "crash", None),
    (
        "grader_crashed",
        _facts(
            solution=_solution(),
            grader=_verdict(
                returncode=2,
                overall=None,
                correctness=None,
                output="Traceback (most recent call last):\nBoom",
            ),
        ),
        "infra",
        None,
    ),
    (
        "grader_docker_error",
        _facts(
            solution=_solution(),
            grader=_verdict(
                infra_detail="Docker image 'python:3.11-slim' not found"
            ),
        ),
        "infra",
        None,
    ),
    (
        "pass",
        _claimed(returncode=0, overall=True, correctness=True),
        "pass",
        None,
    ),
    (
        "over_claim_time",
        _claimed(errors=("Time 130.0s exceeds limit 120.0s",)),
        "latency",
        "Time 130.0s exceeds limit 120.0s",
    ),
    (
        "over_claim_input_tokens",
        _claimed(errors=("Input tokens 7000 exceeds limit 6000",)),
        "budget",
        None,
    ),
    (
        "over_claim_iterations",
        _claimed(errors=("Iterations 11 exceeds limit 10",)),
        "budget",
        None,
    ),
    (
        "over_claim_within_limits",
        _claimed(
            output="Correctness check detail: NameError: name 'remove_Occ' "
            "is not defined\nCorrectness: FAILED\nOverall: FAILED\n"
        ),
        "logic",
        "NameError",
    ),
    (
        "budget_exhausted",
        _errored("Budget exhausted: iteration limit reached"),
        "budget",
        None,
    ),
    (
        "budget_exceeded",
        _errored("Budget exceeded: hard input limit"),
        "budget",
        None,
    ),
    (
        "provider",
        _errored(
            "LLM generation failed: all providers exhausted for model 'm' "
            "(last failure: rate limited)"
        ),
        "provider",
        None,
    ),
    ("deadline", _errored("Task deadline exceeded"), "latency", None),
    (
        "mcp_infra",
        _errored("MCP client error: connection closed"),
        "infra",
        None,
    ),
    (
        "sandbox_infra",
        _errored("Agent loop failed: SandboxError: worker died"),
        "infra",
        None,
    ),
    (
        "unknown_loop_error",
        _errored("Agent loop failed: ValueError: boom"),
        "crash",
        None,
    ),
    (
        "no_error_recorded",
        _facts(solution=_solution(), grader=_verdict()),
        "crash",
        None,
    ),
]


@pytest.mark.parametrize(
    ("name", "facts", "category", "detail_sub"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_classify(
    name: str, facts: RunFacts, category: str, detail_sub: str | None
) -> None:
    assert category in CATEGORIES
    result = classify(facts)
    assert result[0] == category
    if detail_sub is not None:
        assert detail_sub in result[1]
