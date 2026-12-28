"""Classify one benchmark run into an outcome (category, detail)."""

import re
from dataclasses import dataclass
from typing import Any

from benchmarks.moulinette import GraderVerdict, correctness_detail
from models import SolutionOutput

CATEGORIES = (
    "pass",
    "logic",
    "budget",
    "latency",
    "crash",
    "provider",
    "infra",
)

INFRA_WORDING_RE = re.compile(r"(?i)\b(mcp|sandbox|worker)\b")


@dataclass
class RunFacts:
    exit_code: int | None
    timed_out: bool
    solution: SolutionOutput | None
    grader: GraderVerdict | None
    dump_error: str | None = None
    interrupted: bool = False
    overtime: bool = False
    overturned: str | None = None
    extras: dict[str, Any] | None = None


def classify(facts: RunFacts) -> tuple[str, str]:
    """The first matching rule wins; details carry the evidence."""
    if facts.dump_error is not None:
        return ("infra", "dump failed: " + facts.dump_error)
    if facts.interrupted:
        return ("infra", "interrupted by operator")
    if facts.timed_out:
        return ("latency", "agent killed at the time limit")
    if facts.overtime:
        return (
            "latency",
            "overtime: wall time exceeded the benchmark time limit",
        )
    if facts.exit_code not in (0, None):
        return ("crash", f"agent exited with code {facts.exit_code}")
    if facts.solution is None:
        return ("crash", "no loadable solution.json")
    grader = facts.grader
    if (
        grader is None
        or grader.timed_out
        or grader.returncode not in (0, 1)
        or grader.overall is None
    ):
        output = grader.output if grader is not None else ""
        first_line = output.splitlines()[0] if output else ""
        return ("infra", "validate did not produce a verdict: " + first_line)
    if grader.infra_detail is not None:
        return ("infra", grader.infra_detail.splitlines()[0])
    if facts.overturned is not None:
        return ("logic", facts.overturned)
    if grader.overall:
        return ("pass", "")
    if facts.solution.success:
        return _classify_claimed(grader)
    return _classify_error(facts.solution.error)


def _classify_claimed(grader: GraderVerdict) -> tuple[str, str]:
    for line in grader.errors:
        if line.startswith("Time"):
            return ("latency", line)
    for line in grader.errors:
        if line.startswith(("Iterations", "Input tokens", "Output tokens")):
            return ("budget", "; ".join(grader.errors))
    detail = correctness_detail(grader.output)
    return ("logic", detail or "grader rejected the submission")


def _classify_error(error: str | None) -> tuple[str, str]:
    if error is None:
        return ("crash", "no error recorded")
    detail = error[:200]
    if error.startswith(("Budget exhausted", "Budget exceeded")):
        return ("budget", detail)
    if error.startswith("LLM generation failed"):
        return ("provider", detail)
    if error.startswith("Task deadline exceeded"):
        return ("latency", detail)
    if INFRA_WORDING_RE.search(error):
        return ("infra", detail)
    return ("crash", detail)
