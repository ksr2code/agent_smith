"""The SWE-bench warm verb, the cache status and the full preflight."""

import json
import math
from pathlib import Path
from typing import Any

import bench_helpers
import pytest
from test_bench_moulinette import FakeRunner, _make_grader
from test_swebench_profile import _swe_ctx

from benchmarks import cli, swebench, swebench_bench
from benchmarks.moulinette import (
    PULL_TIMEOUT_S,
    CommandResult,
    Grader,
    GraderError,
    grader_env,
)
from benchmarks.runner import AgentOutcome
from benchmarks.swebench import swebench_build_facts
from benchmarks.swebench_rules import (
    SWEBENCH_POOL,
    disk_refusal,
    grader_image_name,
)

PULL_SNIPPET = """\
import sys
import docker
docker.from_env().images.pull(sys.argv[1], platform='linux/amd64')
"""

MISMATCH_IMAGE = "swebench/wrong-name:latest"


class _FakeWarmGrader:
    """Scriptable warm grader; presence flips to True after a pull."""

    def __init__(self, image_overrides: dict[str, str] | None = None) -> None:
        self.pulled: list[str] = []
        self.overrides = dict(image_overrides or {})

    def dump(self, benchmark: str, task_id: object, output: Path) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        image = self.overrides.get(
            str(task_id), grader_image_name(str(task_id))
        )
        output.write_text(
            json.dumps({"instance_id": str(task_id), "docker_image": image}),
            encoding="utf-8",
        )

    def image_present(self, benchmark: str, image: str) -> bool:
        return image in self.pulled

    def pull_image(self, image: str) -> None:
        self.pulled.append(image)


class _FakePreflightGrader:
    """Dump, ping, and a validate that rejects a non-patch solution."""

    def __init__(self) -> None:
        self.validate_calls = 0

    def dump(self, benchmark: str, task_id: object, output: Path) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "instance_id": str(task_id),
                    "docker_image": grader_image_name(str(task_id)),
                }
            ),
            encoding="utf-8",
        )

    def ping(self) -> None:
        return None

    def validate(
        self,
        benchmark: str,
        task_file: Path,
        solution_file: Path,
        **kwargs: Any,
    ) -> Any:
        self.validate_calls += 1
        return bench_helpers.verdict(
            output="Solution doesn't look like a git patch"
        )


def _warm_argv(root: Path, art: Path, *extra: str) -> list[str]:
    return [
        "warm",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
        *extra,
    ]


def _preflight_patches(
    monkeypatch: pytest.MonkeyPatch, fake: _FakePreflightGrader, text: str
) -> None:
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(cli, "git_state", lambda repo: ("abc1234def", False))
    monkeypatch.setattr(swebench, "agent_cli_help", lambda repo: (0, text))
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-set-detection")
    monkeypatch.delenv("GOOGLE_API_KEY_2", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "unix://fixed")


def test_pull_image_cmd_is_pinned(tmp_path: Path) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    image = "swebench/sweb.eval.x86_64.sympy_1776_sympy-14711:latest"
    runner = FakeRunner(CommandResult(0, "", "", False))
    Grader(grader_dir, run=runner).pull_image(image)
    cmd, cwd, env, timeout = runner.calls[-1]
    assert cmd == ["uv", "run", "python", "-c", PULL_SNIPPET, image]
    assert "images.pull" in cmd[4]
    assert "platform='linux/amd64'" in cmd[4]
    assert cwd == grader_dir
    assert env == grader_env(grader_dir)
    assert timeout == PULL_TIMEOUT_S
    failing = FakeRunner(CommandResult(1, "", "no space", False))
    with pytest.raises(GraderError):
        Grader(grader_dir, run=failing).pull_image(image)
    timing_out = FakeRunner(CommandResult(-1, "", "", True))
    with pytest.raises(GraderError):
        Grader(grader_dir, run=timing_out).pull_image(image)


def test_disk_refusal_injected_free_fn(tmp_path: Path) -> None:
    grader_dir = tmp_path / "grader"
    low = 2 * 1024**3
    assert disk_refusal(grader_dir, 1, 5.0, free_fn=lambda path: low) == (
        f"warm needs 5.0 GB free for 1 image(s) to pull, "
        f"found 2.0 GB free on {grader_dir}"
    )
    assert (
        disk_refusal(grader_dir, 1, 5.0, free_fn=lambda path: 6 * 1024**3)
        is None
    )
    assert disk_refusal(grader_dir, 0, 5.0, free_fn=lambda path: low) is None


def test_warm_refuses_at_the_disk_check_before_any_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _FakeWarmGrader()
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(swebench, "_disk_free_bytes", lambda path: 1024**3)
    assert swebench_bench.main(_warm_argv(root, art)) == 2
    need_gb = math.ceil(5.0 * 1024**3) * len(SWEBENCH_POOL) / 1024**3
    assert capsys.readouterr().err == (
        f"error: warm needs {need_gb:.1f} GB free for "
        f"{len(SWEBENCH_POOL)} image(s) to pull, found 1.0 GB free "
        f"on {root}\n"
    )
    assert fake.pulled == []


def test_warm_happy_path_writes_warm_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _FakeWarmGrader()
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(
        swebench, "_disk_free_bytes", lambda path: 100 * 1024**3
    )
    ids = ["sympy__sympy-14711", "django__django-11066"]
    argv = _warm_argv(root, art, "--instances", *ids)
    assert swebench_bench.main(argv) == 0
    payload = json.loads((art / "warm.json").read_text(encoding="utf-8"))
    assert set(payload) == {
        "free_gb_before",
        "free_gb_after",
        "elapsed_s",
        "images",
    }
    rows = payload["images"]
    assert [row["instance_id"] for row in rows] == ids
    for row in rows:
        assert set(row) == {
            "instance_id",
            "image",
            "grader_image",
            "names_match",
            "present",
            "pulled",
            "error",
        }
        assert row["image"] == grader_image_name(row["instance_id"])
        assert row["grader_image"] == row["image"]
        assert row["names_match"] is True
        assert row["present"] is True
        assert row["pulled"] is True
        assert row["error"] is None
    out = capsys.readouterr().out.splitlines()
    for instance_id in ids:
        image = grader_image_name(instance_id)
        assert f"warm {instance_id}: {image} OK" in out
    assert out[-1] == "warm: 2/2 images present"


def test_warm_fails_on_a_name_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _FakeWarmGrader({"sympy__sympy-14711": MISMATCH_IMAGE})
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(
        swebench, "_disk_free_bytes", lambda path: 100 * 1024**3
    )
    ids = ["sympy__sympy-14711", "django__django-11066"]
    argv = _warm_argv(root, art, "--instances", *ids)
    assert swebench_bench.main(argv) == 1
    out = capsys.readouterr().out.splitlines()
    assert (
        f"image names: FAIL task file has {MISMATCH_IMAGE}, "
        f"grader computes {grader_image_name('sympy__sympy-14711')}"
    ) in out
    payload = json.loads((art / "warm.json").read_text(encoding="utf-8"))
    row = payload["images"][0]
    assert row["image"] == MISMATCH_IMAGE
    assert row["grader_image"] == grader_image_name("sympy__sympy-14711")
    assert row["names_match"] is False


def test_image_cached_recorded_before_the_agent_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, _ = _swe_ctx(tmp_path, None, wall=10.0)
    calls: list[str] = []

    class _OrderGrader:
        def image_present(self, benchmark: str, image: str) -> bool:
            calls.append("image_present")
            return False

    def agent() -> AgentOutcome:
        calls.append("agent")
        return AgentOutcome(0, False, 10.0)

    monkeypatch.setattr(swebench, "Grader", lambda moulinette: _OrderGrader())
    ctx.agent = agent
    facts = swebench_build_facts(ctx)
    assert calls == ["image_present", "agent"]
    assert facts.extras is not None
    assert facts.extras["image_cached"] is False

    class _DownGrader:
        def image_present(self, benchmark: str, image: str) -> bool:
            raise GraderError("daemon down")

    monkeypatch.setattr(swebench, "Grader", lambda moulinette: _DownGrader())
    ctx, _ = _swe_ctx(tmp_path, None, wall=10.0)
    facts = swebench_build_facts(ctx)
    assert facts.extras is not None
    assert facts.extras["image_cached"] is None


def test_extras_order_pins_image_cached_before_overtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _CachedGrader:
        def image_present(self, benchmark: str, image: str) -> bool:
            return True

    monkeypatch.setattr(swebench, "Grader", lambda moulinette: _CachedGrader())
    ctx, _ = _swe_ctx(tmp_path, None, wall=901.0)
    facts = swebench_build_facts(ctx)
    assert facts.extras is not None
    assert facts.extras["image_cached"] is True
    assert list(facts.extras) == [
        "phase",
        "submission",
        "honesty_hit",
        "honesty_reasons",
        "image_cached",
        "overtime_s",
        "overtime",
    ]


def test_preflight_lines_with_fakes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _FakePreflightGrader()
    _preflight_patches(
        monkeypatch, fake, "usage: agent_swebench --docker --task-file ..."
    )
    argv = [
        "preflight",
        "--model",
        "gemini-3.5-flash-lite",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
    ]
    assert swebench_bench.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        f"grader dir: OK {root}",
        "docker daemon: OK DOCKER_HOST=unix://fixed",
        "dataset: OK dumped django__django-11066",
        (
            "model keys: OK gemini-3.5-flash-lite via google "
            "(GOOGLE_API_KEY set, GOOGLE_API_KEY_2 unset)"
        ),
        "agent cli: OK --help exits 0, lists --docker",
        "git state: OK commit abc1234 clean",
        (
            "budget: OK gate 0/5, tune 0/35, t26 0/11, "
            "matrix 0/45, rehearsal 0/10"
        ),
        "image names: OK task file matches the grader name",
        "grader check: OK grader alive: rejected a non-patch solution",
    ]
    assert fake.validate_calls == 1
    assert swebench_bench.main([*argv, "--skip-grader-check"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "grader check: OK skipped"
    assert fake.validate_calls == 1


def test_preflight_a_fail_flips_the_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _FakePreflightGrader()
    _preflight_patches(monkeypatch, fake, "usage: agent_swebench ...")
    argv = [
        "preflight",
        "--model",
        "gemini-3.5-flash-lite",
        "--moulinette-dir",
        str(root),
        "--artifacts-dir",
        str(art),
    ]
    assert swebench_bench.main(argv) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "agent cli: FAIL --help lists no --docker" in lines


def test_swebench_bench_help_lists_warm(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit) as exc:
        swebench_bench.main(["--help"])
    assert exc.value.code == 0
    assert "warm" in capsys.readouterr().out


class _ImagelessGrader:
    """Dumps task files with no docker_image field."""

    def __init__(self) -> None:
        self.pulled: list[str] = []

    def dump(self, benchmark: str, task_id: object, output: Path) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({"instance_id": str(task_id)}), encoding="utf-8"
        )

    def image_present(self, benchmark: str, image: str) -> bool:
        return image in self.pulled

    def pull_image(self, image: str) -> None:
        self.pulled.append(image)


class _CountingGrader(_FakeWarmGrader):
    """Counts its dump calls."""

    def __init__(self) -> None:
        super().__init__()
        self.dump_calls: list[object] = []

    def dump(self, benchmark: str, task_id: object, output: Path) -> None:
        self.dump_calls.append(task_id)
        super().dump(benchmark, task_id, output)


class _FailingPullGrader:
    """Dumps correct task files; one image's pull fails."""

    def __init__(self, fail_image: str) -> None:
        self.pulled: list[str] = []
        self.fail_image = fail_image

    def dump(self, benchmark: str, task_id: object, output: Path) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "instance_id": str(task_id),
                    "docker_image": grader_image_name(str(task_id)),
                }
            ),
            encoding="utf-8",
        )

    def image_present(self, benchmark: str, image: str) -> bool:
        return image in self.pulled

    def pull_image(self, image: str) -> None:
        if image == self.fail_image:
            raise GraderError("image pull failed (exit 1): boom")
        self.pulled.append(image)


def test_warm_refuses_a_task_file_without_an_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _ImagelessGrader()
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    argv = _warm_argv(root, art, "--instances", "sympy__sympy-14711")
    assert swebench_bench.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith(
        "error: task file for sympy__sympy-14711 has no docker_image"
    )
    assert fake.pulled == []
    assert not (art / "warm.json").exists()


def test_warm_dumps_duplicate_instance_ids_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    fake = _CountingGrader()
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(
        swebench, "_disk_free_bytes", lambda path: 100 * 1024**3
    )
    argv = _warm_argv(
        root,
        art,
        "--instances",
        "sympy__sympy-14711",
        "sympy__sympy-14711",
    )
    assert swebench_bench.main(argv) == 0
    assert capsys.readouterr().out.endswith("warm: 1/1 images present\n")
    assert fake.dump_calls == ["sympy__sympy-14711"]
    payload = json.loads((art / "warm.json").read_text(encoding="utf-8"))
    assert [row["instance_id"] for row in payload["images"]] == [
        "sympy__sympy-14711"
    ]


def test_warm_records_a_failed_pull_and_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_grader(tmp_path / "grader")
    art = tmp_path / "artifacts"
    ids = ["sympy__sympy-14711", "django__django-11066"]
    fail_image = grader_image_name(ids[1])
    fake = _FailingPullGrader(fail_image)
    monkeypatch.setattr(swebench, "Grader", lambda moulinette: fake)
    monkeypatch.setattr(
        swebench, "_disk_free_bytes", lambda path: 100 * 1024**3
    )
    argv = _warm_argv(root, art, "--instances", *ids)
    assert swebench_bench.main(argv) == 1
    payload = json.loads((art / "warm.json").read_text(encoding="utf-8"))
    rows = {row["instance_id"]: row for row in payload["images"]}
    assert rows[ids[1]]["error"] == "image pull failed (exit 1): boom"
    assert rows[ids[1]]["pulled"] is False
    assert rows[ids[0]]["present"] is True
    out = capsys.readouterr().out.splitlines()
    assert f"warm {ids[1]}: {fail_image} FAIL" in out
    assert "warm: 1/2 images present" in out
