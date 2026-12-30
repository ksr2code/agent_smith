"""Seeded task samples, split names and the dataset digest."""

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

from benchmarks.records import RunKey

TaskId = TypeVar("TaskId", int, str)

DATASET_RELATIVE = (
    Path("moulinette") / "mbpp" / "data" / "sanitized_tasks.json"
)


def _dataset(moulinette: Path) -> Path:
    return moulinette / DATASET_RELATIVE


def split_names(moulinette: Path) -> list[str]:
    """The sorted split names in the grader's sanitized_tasks.json."""
    tasks = json.loads(_dataset(moulinette).read_text(encoding="utf-8"))
    return sorted({str(task["split"]) for task in tasks})


def split_ids(moulinette: Path, split: str) -> list[int]:
    """Sorted task ids of `split`, from the grader's sanitized_tasks.json."""
    tasks = json.loads(_dataset(moulinette).read_text(encoding="utf-8"))
    present = sorted({str(task["split"]) for task in tasks})
    if split not in present:
        raise ValueError(
            f"unknown split {split!r}: dataset has {', '.join(present)}"
        )
    return sorted(
        int(task["task_id"]) for task in tasks if task["split"] == split
    )


def pick_ids(pool: Sequence[TaskId], n: int, seed: int) -> list[TaskId]:
    """A deterministic sorted sample of n ids, independent of pool order."""
    if not 0 < n <= len(pool):
        raise ValueError(f"cannot pick {n} ids from a pool of {len(pool)}")
    return sorted(random.Random(seed).sample(sorted(pool), n))


def sample_keys(
    pool: Sequence[TaskId],
    label: str,
    split: str,
    model: str,
    artifacts: Path,
    seeds: Sequence[int],
    n: int,
) -> list[RunKey]:
    """The batch's keys, deduped, skipping already recorded runs."""
    keys: list[RunKey] = []
    seen: set[RunKey] = set()
    for seed in seeds:
        for task_id in pick_ids(pool, n, seed):
            key = RunKey(label, split, seed, task_id, model)
            if key in seen:
                continue
            if (key.dir_under(artifacts) / "result.json").is_file():
                continue
            seen.add(key)
            keys.append(key)
    return keys


def dataset_digest(moulinette: Path) -> str:
    """First 16 hex chars of the dataset file's sha256."""
    return hashlib.sha256(_dataset(moulinette).read_bytes()).hexdigest()[:16]
