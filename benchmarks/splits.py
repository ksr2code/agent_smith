"""Seeded task samples from the grader's own MBPP dataset."""

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path

DATASET_RELATIVE = (
    Path("moulinette") / "mbpp" / "data" / "sanitized_tasks.json"
)


def _dataset(moulinette: Path) -> Path:
    return moulinette / DATASET_RELATIVE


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


def pick_ids(pool: Sequence[int], n: int, seed: int) -> list[int]:
    """A deterministic sorted sample of n ids, independent of pool order."""
    if not 0 < n <= len(pool):
        raise ValueError(f"cannot pick {n} ids from a pool of {len(pool)}")
    return sorted(random.Random(seed).sample(sorted(pool), n))


def dataset_digest(moulinette: Path) -> str:
    """First 16 hex chars of the dataset file's sha256."""
    return hashlib.sha256(_dataset(moulinette).read_bytes()).hexdigest()[:16]
