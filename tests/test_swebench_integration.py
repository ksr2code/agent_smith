"""Opt-in SWE-bench integration probes against the real grader."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

if os.environ.get("AGENT_SMITH_INTEGRATION") != "1":
    pytest.skip(
        "opt-in: set AGENT_SMITH_INTEGRATION=1", allow_module_level=True
    )

from benchmarks.moulinette import (
    INFRA_VALIDATION_PREFIX,
    Grader,
    GraderError,
    GraderNotFound,
    moulinette_dir,
)

try:
    MOULINETTE = moulinette_dir()
except GraderNotFound as exc:
    pytest.skip(f"no grader dir: {exc}", allow_module_level=True)

try:
    Grader(MOULINETTE).ping("swebench")
except (GraderError, OSError) as exc:
    pytest.skip(
        f"docker daemon: SDK ping failed: {exc}", allow_module_level=True
    )

from benchmarks.records import load_record
from benchmarks.swebench import DEFAULT_REPO_PATTERN
from benchmarks.swebench_bench import main
from benchmarks.swebench_rules import (
    grader_image_name,
    pool_keys,
)

PROBE_MODEL = "gpt-oss-120b"
PROBE_LABEL = "cold-start-probe"
PROBE_SEED = 0
PATCH_SOLUTION = "diff --git a/x b/x\n@@ -1 +1 @@\n"


def _patch_artifact(task_id: str) -> dict[str, object]:
    """A patch-shaped dummy artifact for the grader to run."""
    return {
        "task_id": task_id,
        "benchmark": "swebench",
        "success": True,
        "solution": PATCH_SOLUTION,
        "iterations": 1,
        "total_requests": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time_seconds": 0.0,
        "error": None,
    }


def _absent_instance(grader: Grader) -> str:
    """The first listed instance whose image the daemon lacks."""
    listed = grader.list_swebench_instances(DEFAULT_REPO_PATTERN)
    if not listed:
        pytest.skip(f"no instances listed for {DEFAULT_REPO_PATTERN}")
    for instance_id in listed:
        image = grader_image_name(instance_id)
        if not grader.image_present("swebench", image):
            return instance_id
    pytest.skip("every listed image is already present: nothing to probe")


def test_preflight_against_the_real_grader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The SWE preflight passes end to end against the real grader."""
    code = main(
        [
            "preflight",
            "--model",
            PROBE_MODEL,
            "--artifacts-dir",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    print(captured.out)
    assert code == 0, (
        f"preflight exited {code}:\n{captured.out}\n{captured.err}"
    )
    assert "grader check: OK" in captured.out, captured.out


def test_missing_image_probe_pins_the_graders_failure_text(
    tmp_path: Path,
) -> None:
    """The grader fails a patch on a missing image without pulling."""
    grader = Grader(MOULINETTE)
    instance_id = _absent_instance(grader)
    image = grader_image_name(instance_id)
    task_file = tmp_path / "task.json"
    grader.dump("swebench", instance_id, task_file)
    solution_file = tmp_path / "solution.json"
    solution_file.write_text(
        json.dumps(_patch_artifact(instance_id)), encoding="utf-8"
    )
    verdict = grader.validate("swebench", task_file, solution_file)
    assert verdict.overall is False, verdict.output
    failure_lines = [
        line
        for line in verdict.output.splitlines()
        if line.startswith(INFRA_VALIDATION_PREFIX)
    ]
    assert failure_lines, (
        "no 'Error validating solution:' line, grader output:\n"
        f"{verdict.output}"
    )
    assert not grader.image_present("swebench", image), (
        f"validate pulled {image} after all"
    )


@pytest.mark.skipif(
    importlib.util.find_spec("docker_env") is None,
    reason="needs T22: docker_env is not importable",
)
def test_cold_start_in_docker_mode_needs_t22(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One docker-mode CLI run over a pool task leaves its artifact."""
    keys = pool_keys(PROBE_LABEL, PROBE_MODEL, tmp_path, [PROBE_SEED], 1)
    code = main(
        [
            "run",
            "--label",
            PROBE_LABEL,
            "--phase",
            "gate",
            "--pool",
            "--n-tasks",
            "1",
            "--seeds",
            str(PROBE_SEED),
            "--model",
            PROBE_MODEL,
            "--artifacts-dir",
            str(tmp_path),
            "--devlog",
            str(tmp_path / "devlog.md"),
            "--docker",
        ]
    )
    captured = capsys.readouterr()
    artifact = keys[0].dir_under(tmp_path) / "result.json"
    assert artifact.is_file(), (
        f"run exited {code} without {artifact}:\n"
        f"{captured.out}\n{captured.err}"
    )
    record = load_record(artifact)
    assert code in (0, 1) and record.outcome not in ("crash", "infra"), (
        f"run exited {code}, outcome {record.outcome} "
        f"({record.detail}):\n{captured.out}\n{captured.err}"
    )
