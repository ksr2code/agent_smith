"""The sync verb renders devlog rows with the profile's format."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bench_helpers

from benchmarks.cli import _cmd_sync
from benchmarks.profile import BenchProfile
from benchmarks.records import RunKey, write_record


def _other_profile() -> BenchProfile:
    """A profile whose devlog format differs from MBPP's."""
    fields: dict[str, Any] = {
        "name": "other",
        "agent_module": "agent_mbpp",
        "cli_description": "Other bench profile under test.",
        "run_help": "Run an other-bench batch and record every run",
        "artifacts_dir_name": "other_bench",
        "devlog_file_name": "other_devlog.md",
        "devlog_title": "# Other bench devlog\n",
        "devlog_columns": ("run_id", "outcome"),
        "devlog_row": lambda record: f"ROW::{record.run_id}",
        "targets": (0.80, 100.0),
        "final_check_section": lambda summary: "- Final check: -",
        "dataset_digest": lambda moulinette: "deadbeefdeadbeef",
        "select": lambda args, moulinette: [],
        "agent_argv": lambda cfg, task, solution, run_dir: [],
        "build_facts": lambda ctx: None,
        "add_arguments": lambda parser: None,
        "preflight_checks": lambda args: [],
    }
    return BenchProfile(**fields)


def test_sync_uses_the_profile_format(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    for task_id in (11, 12):
        record = bench_helpers.make_record(label="A", task_id=task_id)
        key = RunKey(
            record.label,
            record.split,
            record.seed,
            record.task_id,
            record.model,
        )
        write_record(record, key.dir_under(art) / "result.json")
    devlog = tmp_path / "devlog.md"
    exit_code = _cmd_sync(
        SimpleNamespace(artifacts_dir=art, devlog=devlog), _other_profile()
    )
    assert exit_code == 0
    assert devlog.read_text(encoding="utf-8") == (
        "# Other bench devlog\n"
        "\n"
        "| run_id | outcome |\n"
        "| --- | --- |\n"
        "ROW::A/train-1/m/11\n"
        "ROW::A/train-1/m/12\n"
    )
