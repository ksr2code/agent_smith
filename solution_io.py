"""Task loading and solution saving for the grader's JSON contract.

models.py holds the frozen grader classes; helpers live here (task
dispatch, solution write, totals formula).
"""

import json
import os
from collections.abc import Sequence
from pathlib import Path

from models import (
    MBPPTaskInput,
    SolutionOutput,
    StepMetrics,
    SWEBenchTaskInput,
)

Task = MBPPTaskInput | SWEBenchTaskInput


def load_task(path: Path | str) -> Task:
    """Dispatch on ``task_id`` (MBPP) vs ``instance_id`` (SWE-bench)."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(
            f"{path}: task JSON must be an object, got {type(data).__name__}"
        )
    has_instance = "instance_id" in data
    has_task_id = "task_id" in data
    if has_instance and has_task_id:
        raise ValueError(
            f"{path}: has both 'task_id' and 'instance_id'; cannot dispatch"
        )
    if has_instance:
        return SWEBenchTaskInput.model_validate(data)
    if has_task_id:
        return MBPPTaskInput.model_validate(data)
    raise ValueError(
        f"{path}: has neither 'task_id' (MBPP) nor 'instance_id' (SWE-bench)"
    )


def save_solution(sol: SolutionOutput, path: Path | str) -> None:
    """Write indent=2 JSON + newline atomically (tmp sibling, os.replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = sol.model_dump_json(indent=2) + "\n"
    temp = target.with_suffix(target.suffix + ".tmp")
    try:
        temp.write_text(payload, encoding="utf-8")
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    os.replace(temp, target)


def totals_from_steps(steps: Sequence[StepMetrics]) -> tuple[int, int, int]:
    """``(input sum, output sum, steps + retries)`` — single source;
    never recompute totals elsewhere.
    """
    total_input = sum(step.input_tokens for step in steps)
    total_output = sum(step.output_tokens for step in steps)
    total_requests = len(steps) + sum(step.retries for step in steps)
    return total_input, total_output, total_requests
