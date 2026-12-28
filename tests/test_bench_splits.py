"""Seeded sampling from the grader's MBPP dataset."""

import json
from pathlib import Path

import pytest

from benchmarks.splits import dataset_digest, pick_ids, split_ids


def _fake_grader(tmp_path: Path) -> Path:
    grader = tmp_path / "grader"
    dataset = grader / "moulinette" / "mbpp" / "data"
    dataset.mkdir(parents=True)
    tasks = [
        {"task_id": 11, "split": "train"},
        {"task_id": 12, "split": "test"},
        {"task_id": 13, "split": "train"},
    ]
    (dataset / "sanitized_tasks.json").write_text(
        json.dumps(tasks), encoding="utf-8"
    )
    return grader


def test_pick_ids_is_deterministic() -> None:
    forward = pick_ids(list(range(2, 810)), 20, 101)
    backward = pick_ids(list(reversed(range(2, 810))), 20, 101)
    assert forward == backward
    assert len(forward) == 20
    assert len(set(forward)) == 20
    assert all(2 <= task_id < 810 for task_id in forward)
    assert forward == sorted(forward)


def test_pick_ids_known_values() -> None:
    assert pick_ids(list(range(1, 101)), 5, 7) == [7, 20, 42, 51, 84]
    assert pick_ids(list(range(1, 101)), 5, 8) == [17, 25, 30, 48, 49]


def test_pick_ids_rejects_impossible_sizes() -> None:
    pool = list(range(10))
    with pytest.raises(ValueError):
        pick_ids(pool, len(pool) + 1, 1)
    with pytest.raises(ValueError):
        pick_ids(pool, 0, 1)


def test_split_ids_reads_the_grader_dataset(tmp_path: Path) -> None:
    grader = _fake_grader(tmp_path)
    assert split_ids(grader, "train") == [11, 13]
    assert split_ids(grader, "test") == [12]
    with pytest.raises(ValueError) as excinfo:
        split_ids(grader, "nope")
    assert "train" in str(excinfo.value)
    assert "test" in str(excinfo.value)


def test_dataset_digest_tracks_the_file(tmp_path: Path) -> None:
    grader = _fake_grader(tmp_path)
    digest = dataset_digest(grader)
    assert len(digest) == 16
    assert set(digest) <= set("0123456789abcdef")
    path = grader / "moulinette" / "mbpp" / "data" / "sanitized_tasks.json"
    path.write_text("[]", encoding="utf-8")
    assert dataset_digest(grader) != digest
