"""Run ordinary Python idioms and optional MBPP examples in fresh Workers.
T07 L408-410 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import json
import os
import time
from unittest.mock import Mock

import pytest

from benchmarks.moulinette import moulinette_dir
from benchmarks.splits import DATASET_RELATIVE
from sandbox.config import load_config
from sandbox.process import SandboxProcess


def _check_worker(source: str) -> None:
    """Require the Worker to reach the final check without calling a tool."""
    dispatcher = Mock(spec_set=["call"])
    worker = SandboxProcess(load_config(None), [], dispatcher)
    try:
        worker.start()
        result = worker.execute(
            source + "\nprint('checks complete')\n",
            task_deadline=time.monotonic() + 30,
        )
    finally:
        worker.shutdown()
    dispatcher.call.assert_not_called()
    if result.status != "ok" or not result.stdout.endswith(
        "checks complete\n"
    ):
        pytest.fail(
            f"Worker did not finish the checks (status: {result.status})",
            pytrace=False,
        )


def test_worker_sequence_idioms() -> None:
    """Check that the attribute policy allows ordinary sequence methods."""
    _check_worker("""
class Pair:
    def __init__(self, a, b):
        self.items = (a, b)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, index):
        return self.items[index]

pair = Pair(3, 5)
assert pair.__class__.__name__ == "Pair"
assert len(pair) == 2 and list(pair) == [3, 5] and pair[1] == 5
""")


# Fixed IDs keep repeated runs comparable. Only use training examples.
FEWSHOT = (2, 3, 4, 6, 7, 8, 9)
TRAIN = (602, 603, 604, 605, 606, 607, 608, 610, 611, 612, 614, 615, 616)


@pytest.mark.skipif(
    os.environ.get("T07_MBPP_TESTS") != "1",
    reason="Opt in with T07_MBPP_TESTS=1 and a local grader checkout",
)
@pytest.mark.parametrize("task_id", FEWSHOT + TRAIN)
def test_reference_solution(task_id: int) -> None:
    """Run the supplied assertions locally, without an agent or model."""
    path = moulinette_dir() / DATASET_RELATIVE
    tasks = json.loads(path.read_text(encoding="utf-8"))
    task = next(row for row in tasks if row["task_id"] == task_id)
    assert task["split"] == ("fewshot" if task_id in FEWSHOT else "train")
    assert task["test_list"]
    _check_worker(
        "\n".join([task["code"], *task["test_imports"], *task["test_list"]])
    )
