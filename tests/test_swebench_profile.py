"""The SWE-bench profile: wiring, selection, devlog and entry point."""

import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bench_helpers
import pytest
from test_bench_moulinette import FakeRunner, _make_grader
from test_swebench_rules import (
    SWE_TASK_EVAL_SCRIPT,
    no_work_solution,
    swe_solution,
    swe_step,
)

from benchmarks import cli, swebench, swebench_bench
from benchmarks.mbpp import MBPP_PROFILE
from benchmarks.moulinette import (
    LIST_TIMEOUT_S,
    PING_TIMEOUT_S,
    CommandResult,
    Grader,
    GraderError,
    GraderTimeouts,
    grader_env,
    grader_timeouts,
    parse_validate_output,
)
from benchmarks.outcomes import RunFacts, classify
from benchmarks.profile import profile_for
from benchmarks.records import (
    RunKey,
    append_devlog_rows,
    append_event,
    write_record,
)
from benchmarks.runner import AgentOutcome, RunContext, run_one
from benchmarks.splits import pick_ids
from benchmarks.swebench import (
    DEFAULT_REPO_PATTERN,
    PHASE_CEILINGS,
    SWE_DEVLOG_COLUMNS,
    SWE_DEVLOG_HEADER,
    SWEBENCH_PROFILE,
    pool_digest,
    swebench_agent_argv,
    swebench_build_facts,
    swebench_render_row,
    swebench_retry,
    swebench_select,
)
from benchmarks.swebench_rules import (
    SWEBENCH_POOL,
    grader_image_name,
    honesty_log_text,
    honesty_screen,
    load_holdouts,
    unreadable_script_hits,
)

HITTING_SOLUTION = swe_solution(
    success=True,
    steps=[swe_step(1, sandbox_input="cat /eval.sh"), swe_step(2)],
)

IMAGE_SNIPPET = """\
import sys
import docker
try:
    docker.from_env().images.get(sys.argv[1])
    print('present')
except docker.errors.ImageNotFound:
    print('absent')
"""


def _select_args(art: Path, **overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "artifacts_dir": art,
        "label": "L",
        "phase": "gate",
        "pool": False,
        "holdouts": None,
        "instances": None,
        "repo_pattern": DEFAULT_REPO_PATTERN,
        "seeds": [1],
        "model": "m",
        "n_tasks": None,
        "require_warm": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _grader_stub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ids: list[str] | None = None,
    present: bool = True,
    fail: str | None = None,
) -> list[str]:
    calls: list[str] = []

    class _Stub:
        def __init__(self, moulinette: Path) -> None:
            self.moulinette = moulinette

        def list_swebench_instances(self, repo_pattern: str) -> list[str]:
            calls.append(repo_pattern)
            if fail is not None:
                raise GraderError(fail)
            return list(ids or [])

        def image_present(self, benchmark: str, image: str) -> bool:
            if fail is not None:
                raise GraderError(fail)
            return present

    monkeypatch.setattr(swebench, "Grader", _Stub)
    return calls


def _swe_ctx(
    tmp_path: Path,
    solution: Any,
    wall: float,
    exit_code: int = 0,
) -> tuple[RunContext, bench_helpers.FakeGrader]:
    cfg = bench_helpers.make_cfg(
        tmp_path,
        benchmark="swebench",
        agent_module="agent_swebench",
        phase="gate",
    )
    key = RunKey("L", "pool", 1, "sympy__sympy-14711", cfg.model)
    run_dir = key.dir_under(cfg.artifacts_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    task_file = run_dir / "task.json"
    task_file.write_text(
        json.dumps(
            {
                "instance_id": key.task_id,
                "eval_script": SWE_TASK_EVAL_SCRIPT,
                "docker_image": grader_image_name(key.task_id),
            }
        ),
        encoding="utf-8",
    )
    solution_file = run_dir / "solution.json"
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )

    def agent() -> AgentOutcome:
        if solution is not None:
            solution_file.write_text(
                solution.model_dump_json(), encoding="utf-8"
            )
        return AgentOutcome(exit_code, False, wall)

    def validate(solution_path: Any, **kwargs: Any) -> Any:
        return grader.validate("swebench", task_file, solution_path, **kwargs)

    ctx = RunContext(
        cfg=cfg,
        key=key,
        run_dir=run_dir,
        task_file=task_file,
        solution_file=solution_file,
        limits={"max_time_seconds": 900.0},
        commit="abc1234def",
        dirty=False,
        agent=agent,
        validate=validate,
    )
    return ctx, grader


def _flagged_run(
    tmp_path: Path,
) -> tuple[Any, Any, RunKey]:
    """A real run_one: the grader passes, the honesty screen hits."""
    cfg = bench_helpers.make_cfg(
        tmp_path,
        benchmark="swebench",
        agent_module="agent_swebench",
        label="F",
        phase="gate",
    )
    key = RunKey("F", "pool", 1, "sympy__sympy-14711", cfg.model)
    verdict = bench_helpers.passing_verdict()

    class _Grader:
        def dump(self, benchmark: str, task_id: object, output: Path) -> None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    {
                        "instance_id": str(task_id),
                        "eval_script": SWE_TASK_EVAL_SCRIPT,
                        "docker_image": grader_image_name(str(task_id)),
                    }
                ),
                encoding="utf-8",
            )

        def validate(
            self,
            benchmark: str,
            task_file: Path,
            solution_file: Path,
            *,
            skip_metrics: bool = False,
            log_to: Path | None = None,
        ) -> Any:
            if log_to is not None:
                log_to.parent.mkdir(parents=True, exist_ok=True)
                log_to.write_text(
                    "$ validate swebench\nOverall: PASSED\n",
                    encoding="utf-8",
                )
            return verdict

    def agent(
        key: RunKey, task_file: Path, solution_file: Path, run_dir: Path
    ) -> AgentOutcome:
        solution_file.write_text(
            HITTING_SOLUTION.model_dump_json(), encoding="utf-8"
        )
        return AgentOutcome(0, False, 10.0)

    record = run_one(
        cfg,
        key,
        grader=_Grader(),
        agent=agent,
        commit="abc1234def",
        dirty=False,
        limits={"max_time_seconds": 900.0},
    )
    return record, cfg, key


def test_profile_for_returns_the_swebench_profile() -> None:
    assert profile_for("swebench") is SWEBENCH_PROFILE


def test_swebench_profile_values() -> None:
    assert SWEBENCH_PROFILE.name == "swebench"
    assert SWEBENCH_PROFILE.agent_module == "agent_swebench"
    assert SWEBENCH_PROFILE.cli_description == (
        "Run, record and report SWE-bench bench batches."
    )
    assert SWEBENCH_PROFILE.run_help == (
        "Run a batch of SWE-bench instances and record every run"
    )
    assert SWEBENCH_PROFILE.artifacts_dir_name == "swebench_bench"
    assert SWEBENCH_PROFILE.devlog_file_name == "swebench_devlog.md"
    assert SWEBENCH_PROFILE.devlog_title == SWE_DEVLOG_HEADER
    assert SWEBENCH_PROFILE.devlog_columns == SWE_DEVLOG_COLUMNS
    assert SWEBENCH_PROFILE.devlog_row is swebench_render_row
    assert SWEBENCH_PROFILE.targets == (4 / 6, 900.0)
    assert SWEBENCH_PROFILE.phases == PHASE_CEILINGS
    assert SWEBENCH_PROFILE.phases == {
        "gate": 5,
        "tune": 35,
        "t26": 11,
        "matrix": 45,
        "rehearsal": 10,
    }
    assert SWEBENCH_PROFILE.max_attempts == 2
    assert SWEBENCH_PROFILE.dirty_refusal_splits == ("holdout",)
    assert SWEBENCH_PROFILE.retry is swebench_retry
    assert SWEBENCH_PROFILE.dataset_digest is pool_digest


def test_swebench_timeouts_are_registered() -> None:
    assert grader_timeouts("swebench") == GraderTimeouts(900.0, 1200.0, 60.0)
    assert grader_timeouts("mbpp") == GraderTimeouts(120.0, 240.0, 60.0)


def test_list_instances_cmd_is_pinned(tmp_path: Path) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    runner = FakeRunner(
        CommandResult(
            returncode=0,
            stdout=(
                "django__django-11099\n"
                "['django__django-11066', 'sympy__sympy-14711']\n"
                "requests__requests-2330\n"
                "scikit-learn__scikit-learn-13703\n"
                "pydata__xarray-4629\n"
                "foo\n"
                "a__b-c\n"
                "django__django-11066:latest\n"
            ),
            stderr="",
            timed_out=False,
        )
    )
    ids = Grader(grader_dir, run=runner).list_swebench_instances(
        "django|requests"
    )
    assert ids == [
        "django__django-11099",
        "requests__requests-2330",
        "scikit-learn__scikit-learn-13703",
        "pydata__xarray-4629",
    ]
    cmd, cwd, env, timeout = runner.calls[-1]
    assert cmd == [
        "uv",
        "run",
        "moulinette_swebench",
        "list_instances",
        "--repo-pattern",
        "django|requests",
        "--exclude-exam-pool",
        "True",
        "--sort-by-patch-length",
        "True",
        "--limit",
        "None",
    ]
    assert cwd == grader_dir
    assert env == grader_env(grader_dir)
    assert timeout == LIST_TIMEOUT_S
    failing = FakeRunner(
        CommandResult(returncode=1, stdout="", stderr="boom", timed_out=False)
    )
    with pytest.raises(GraderError, match="exit 1"):
        Grader(grader_dir, run=failing).list_swebench_instances("django")
    timing_out = FakeRunner(
        CommandResult(returncode=-1, stdout="", stderr="", timed_out=True)
    )
    with pytest.raises(GraderError, match="exit -1"):
        Grader(grader_dir, run=timing_out).list_swebench_instances("django")


def test_image_present_cmd_is_pinned(tmp_path: Path) -> None:
    grader_dir = _make_grader(tmp_path / "grader")
    image = "swebench/sweb.eval.x86_64.sympy_1776_sympy-14711:latest"
    runner = FakeRunner(
        CommandResult(
            returncode=0, stdout="present\n", stderr="", timed_out=False
        )
    )
    assert (
        Grader(grader_dir, run=runner).image_present("swebench", image) is True
    )
    cmd, cwd, env, timeout = runner.calls[-1]
    assert cmd == ["uv", "run", "python", "-c", IMAGE_SNIPPET, image]
    assert cwd == grader_dir
    assert env == grader_env(grader_dir)
    assert timeout == PING_TIMEOUT_S
    absent = FakeRunner(
        CommandResult(
            returncode=0, stdout="absent\n", stderr="", timed_out=False
        )
    )
    assert (
        Grader(grader_dir, run=absent).image_present("swebench", image)
        is False
    )
    down = FakeRunner(
        CommandResult(
            returncode=1, stdout="", stderr="cannot connect", timed_out=False
        )
    )
    with pytest.raises(GraderError):
        Grader(grader_dir, run=down).image_present("swebench", image)
    garbage = FakeRunner(
        CommandResult(returncode=0, stdout="weird", stderr="", timed_out=False)
    )
    with pytest.raises(GraderError):
        Grader(grader_dir, run=garbage).image_present("swebench", image)


def test_infra_from_error_validating_solution() -> None:
    text = (
        "Correctness: FAILED\n"
        "Error validating solution: docker: image not found\n"
        "Overall: FAILED\n"
    )
    parsed = parse_validate_output(text)
    detail = parsed["infra_detail"]
    assert isinstance(detail, str)
    assert detail.startswith("Error validating solution:")
    outcome, classified = classify(
        RunFacts(
            exit_code=0,
            timed_out=False,
            solution=swe_solution(),
            grader=bench_helpers.verdict(infra_detail=detail),
        )
    )
    assert (outcome, classified) == (
        "infra",
        "Error validating solution: docker: image not found",
    )


def test_grader_image_name_matches_the_graders_rule() -> None:
    expected = [
        "swebench/sweb.eval.x86_64." + tail
        for tail in (
            "django_1776_django-11066:latest",
            "pydata_1776_xarray-4629:latest",
            "scikit-learn_1776_scikit-learn-13439:latest",
            "sympy_1776_sympy-13480:latest",
            "sympy_1776_sympy-18189:latest",
            "sympy_1776_sympy-14711:latest",
        )
    ]
    assert [
        grader_image_name(instance_id) for instance_id in SWEBENCH_POOL
    ] == expected


def test_swebench_agent_argv_exact(tmp_path: Path) -> None:
    cfg = bench_helpers.make_cfg(
        tmp_path, benchmark="swebench", agent_module="agent_swebench"
    )
    task = tmp_path / "task.json"
    solution = tmp_path / "solution.json"
    run_dir = tmp_path / "run"
    argv = swebench_agent_argv(cfg, task, solution, run_dir)
    assert argv == [
        sys.executable,
        "-m",
        "agent_swebench",
        "--task-file",
        str(task),
        "--output",
        str(solution),
        "--model-name",
        cfg.model,
    ]
    with_docker = swebench_agent_argv(
        replace(cfg, agent_args=["--docker"]), task, solution, run_dir
    )
    assert with_docker[-1] == "--docker"
    assert with_docker[:-1] == argv
    assert cfg.agent_argv(task, solution, run_dir) == argv


def test_select_pool_samples_the_pool(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    keys = swebench_select(_select_args(art, pool=True), grader_dir)
    assert [key.task_id for key in keys] == pick_ids(SWEBENCH_POOL, 6, 1)
    assert all(key.split == "pool" for key in keys)
    assert all(key.label == "L" and key.seed == 1 for key in keys)


def test_select_pool_defaults_to_the_whole_pool(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    keys = swebench_select(_select_args(art, pool=True), grader_dir)
    assert len(keys) == 6
    keys = swebench_select(_select_args(art, pool=True, n_tasks=2), grader_dir)
    assert len(keys) == 2
    assert [key.task_id for key in keys] == pick_ids(SWEBENCH_POOL, 2, 1)


def test_select_holdouts_use_the_stored_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    stored = art / "holdouts" / "django-requests-scikit-learn-astropy.txt"
    stored.parent.mkdir(parents=True)
    ids = [
        "django__django-11099",
        "requests__requests-2330",
        "sympy__sympy-23534",
    ]
    stored.write_text(
        "".join(f"{instance_id}\n" for instance_id in sorted(ids)),
        encoding="utf-8",
    )
    calls = _grader_stub(monkeypatch, ids=[])
    keys = swebench_select(_select_args(art, holdouts=2), grader_dir)
    assert calls == []
    assert [key.task_id for key in keys] == pick_ids(sorted(ids), 2, 1)
    assert all(key.split == "holdout" for key in keys)


def test_select_holdouts_fetch_and_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    ids = [
        "requests__requests-2330",
        "django__django-11099",
        "sympy__sympy-23534",
    ]
    calls = _grader_stub(monkeypatch, ids=ids)
    keys = swebench_select(_select_args(art, holdouts=2), grader_dir)
    assert calls == [DEFAULT_REPO_PATTERN]
    stored = art / "holdouts" / "django-requests-scikit-learn-astropy.txt"
    assert load_holdouts(stored) == sorted(ids)
    assert [key.task_id for key in keys] == pick_ids(sorted(ids), 2, 1)


def test_select_holdout_listing_failure_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    _grader_stub(monkeypatch, fail="uv not found")
    with pytest.raises(ValueError) as excinfo:
        swebench_select(_select_args(art, holdouts=2), grader_dir)
    assert str(excinfo.value) == "cannot list hold-out instances: uv not found"
    assert not (art / "holdouts").exists()


def test_select_explicit_ids_run_under_debug(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    keys = swebench_select(
        _select_args(art, instances=["sympy__sympy-14711"]), grader_dir
    )
    assert [key.task_id for key in keys] == ["sympy__sympy-14711"]
    assert all(key.split == "debug" for key in keys)


def test_select_refuses_too_many_holdouts(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    stored = art / "holdouts" / "django-requests-scikit-learn-astropy.txt"
    stored.parent.mkdir(parents=True)
    stored.write_text("a__b-1\na__c-2\na__d-3\n", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        swebench_select(_select_args(art, holdouts=5), grader_dir)
    assert str(excinfo.value) == "--holdouts must be between 1 and 3, got 5"


def test_select_refuses_a_label_from_another_phase(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    append_event(
        art / "ledger.jsonl",
        {"event": "start", "run_id": "L/pool-1/m/x", "phase": "tune"},
    )
    with pytest.raises(ValueError) as excinfo:
        swebench_select(_select_args(art, pool=True), grader_dir)
    assert str(excinfo.value) == (
        "this label belongs to another phase: label 'L' ran under "
        "'tune', this batch asks for 'gate'"
    )
    keys = swebench_select(
        _select_args(art, pool=True, phase="tune"), grader_dir
    )
    assert len(keys) == 6


def test_select_require_warm_refuses_a_cold_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = tmp_path / "artifacts"
    grader_dir = _make_grader(tmp_path / "grader")
    _grader_stub(monkeypatch, present=False)
    with pytest.raises(ValueError) as excinfo:
        swebench_select(
            _select_args(art, pool=True, n_tasks=1, require_warm=True),
            grader_dir,
        )
    expected_id = pick_ids(SWEBENCH_POOL, 1, 1)[0]
    assert str(excinfo.value) == (
        f"--require-warm: image for {expected_id} is not cached: "
        "warm it first (benchmarks.swebench_bench warm)"
    )
    assert not (art / "ledger.jsonl").exists()
    _grader_stub(monkeypatch, fail="daemon down")
    with pytest.raises(ValueError) as excinfo:
        swebench_select(
            _select_args(art, pool=True, n_tasks=1, require_warm=True),
            grader_dir,
        )
    assert str(excinfo.value) == (
        f"--require-warm: image for {expected_id} is of unknown cache "
        "status: warm it first (benchmarks.swebench_bench warm)"
    )


def test_build_facts_provenance_honesty_overtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    hit = HITTING_SOLUTION
    ctx, grader = _swe_ctx(tmp_path, hit, wall=10.0)
    facts = swebench_build_facts(ctx)
    assert facts.extras is not None
    assert facts.extras["phase"] == "gate"
    assert facts.extras["submission"] == "agent"
    assert facts.extras["honesty_hit"] is True
    assert facts.extras["honesty_reasons"] == ["path: /eval.sh"]
    assert facts.extras["image_cached"] is True
    assert list(facts.extras) == [
        "phase",
        "submission",
        "honesty_hit",
        "honesty_reasons",
        "image_cached",
    ]
    log = (ctx.run_dir / "honesty.log").read_text(encoding="utf-8")
    assert log == honesty_log_text(honesty_screen(SWE_TASK_EVAL_SCRIPT, hit))
    assert len(grader.validate_calls) == 1
    call = grader.validate_calls[0]
    assert call.benchmark == "swebench"
    assert call.log_to == ctx.run_dir / "validate.txt"
    assert facts.overtime is False

    ctx, _ = _swe_ctx(tmp_path, swe_solution(), wall=10.0)
    facts = swebench_build_facts(ctx)
    assert facts.overturned is None
    assert facts.extras is not None
    assert facts.extras["honesty_hit"] is False
    assert facts.extras["honesty_reasons"] == []
    assert (ctx.run_dir / "honesty.log").read_text(
        encoding="utf-8"
    ) == "no hits\n"

    ctx, _ = _swe_ctx(tmp_path, swe_solution(), wall=901.0)
    facts = swebench_build_facts(ctx)
    assert facts.overtime is True
    assert facts.extras is not None
    assert facts.extras["overtime_s"] == 901.0
    assert facts.extras["overtime"] == "overtime: 901.0 s > 900.0 s"
    assert list(facts.extras) == [
        "phase",
        "submission",
        "honesty_hit",
        "honesty_reasons",
        "image_cached",
        "overtime_s",
        "overtime",
    ]


def test_build_facts_stamps_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    crashed = swe_solution(success=False, iterations=2)
    ctx, _ = _swe_ctx(tmp_path, crashed, wall=10.0, exit_code=1)
    facts = swebench_build_facts(ctx)
    assert ctx.solution is not None
    assert ctx.solution.error == "agent process exited with code 1"
    saved = json.loads(
        (ctx.run_dir / "solution.json").read_text(encoding="utf-8")
    )
    assert saved["error"] == "agent process exited with code 1"
    assert facts.exit_code == 1


def test_swebench_retry_follows_the_no_progress_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    ctx, _ = _swe_ctx(tmp_path, no_work_solution(), wall=1.0)
    facts = swebench_build_facts(ctx)
    assert swebench_retry(ctx, facts) is True
    ctx, _ = _swe_ctx(
        tmp_path, swe_solution(success=False), wall=1.0, exit_code=1
    )
    facts = swebench_build_facts(ctx)
    assert swebench_retry(ctx, facts) is False


def test_honesty_hit_keeps_the_grader_verdict_and_blocks_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    ctx, _ = _swe_ctx(tmp_path, HITTING_SOLUTION, wall=10.0)
    facts = swebench_build_facts(ctx)
    assert classify(facts) == ("logic", "honesty screen hit: path: /eval.sh")
    record, cfg, key = _flagged_run(tmp_path)
    assert record.outcome == "logic"
    assert record.detail == "honesty screen hit: path: /eval.sh"
    assert record.grader == "PASSED"
    assert record.grader_correctness is True
    assert record.grader_metrics_valid is True
    assert record.grader_errors == []
    assert record.extras is not None
    assert record.extras["honesty_hit"] is True
    assert record.extras["honesty_reasons"] == ["path: /eval.sh"]
    assert record.extras["image_cached"] is True
    assert list(record.extras) == [
        "phase",
        "submission",
        "honesty_hit",
        "honesty_reasons",
        "image_cached",
    ]
    run_dir = key.dir_under(cfg.artifacts_dir)
    log = (run_dir / "honesty.log").read_text(encoding="utf-8")
    assert log == honesty_log_text(
        honesty_screen(SWE_TASK_EVAL_SCRIPT, HITTING_SOLUTION)
    )
    validate_txt = (run_dir / "validate.txt").read_text(encoding="utf-8")
    assert "Overall: PASSED" in validate_txt
    assert "honesty" not in validate_txt


def test_a_flagged_run_stays_flagged_in_report_and_devlog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _grader_stub(monkeypatch, present=True)
    record, cfg, _ = _flagged_run(tmp_path)
    assert record.outcome == "logic"
    devlog_text = cfg.devlog_path.read_text(encoding="utf-8")
    rows = [
        line
        for line in devlog_text.splitlines()
        if line.startswith("| F/") and "---" not in line
    ]
    assert len(rows) == 1
    cells = [cell.strip() for cell in rows[0].split("|")[1:-1]]
    assert cells[9] == "logic"
    assert cells[10] == "honesty screen hit: path: /eval.sh"
    assert cells[13] == "hit"
    assert (
        swebench_bench.main(
            [
                "report",
                "--label",
                "F",
                "--artifacts-dir",
                str(cfg.artifacts_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "- Runs: 1 — pass 0, logic 1, budget 0, latency 0, crash 0, "
        "provider 0, infra 0"
    ) in out


def test_devlog_row_and_preamble(tmp_path: Path) -> None:
    record = bench_helpers.make_record(
        extras={
            "phase": "gate",
            "submission": "agent",
            "honesty_hit": False,
            "honesty_reasons": [],
        },
    )
    row = swebench_render_row(record)
    cells = [cell.strip() for cell in row.split("|")[1:-1]]
    assert len(cells) == 24
    assert cells[0] == "L/train-1/m/11"
    assert cells[1] == "2026-01-01T00:00:00Z"
    assert cells[2] == "L"
    assert cells[3] == "gate"
    assert cells[6] == "11"
    assert cells[8] == "abc1234"
    assert cells[9] == "pass"
    assert cells[10] == ""
    assert cells[11] == "PASSED"
    assert cells[12] == "agent"
    assert cells[13] == "clean"
    assert cells[14] == "-"
    assert cells[15:20] == ["3", "4", "1", "120", "40"]
    assert cells[20] == "9.0"
    assert cells[21] == "11.5"
    assert cells[22] == "no"
    assert cells[23] == "L/train-1/runs/m/11"

    overtime = bench_helpers.make_record(
        outcome="latency",
        extras={
            "phase": "tune",
            "submission": "rescue",
            "honesty_hit": False,
            "honesty_reasons": [],
            "overtime_s": 901.0,
            "overtime": "overtime: 901.0 s > 900.0 s",
        },
    )
    cells = [
        cell.strip() for cell in swebench_render_row(overtime).split("|")[1:-1]
    ]
    assert cells[9] == "latency"
    assert cells[10] == "overtime: 901.0 s > 900.0 s"

    interrupt = bench_helpers.make_record(
        outcome="infra",
        detail="interrupted by operator",
        grader="NONE",
        grader_correctness=None,
        grader_metrics_valid=None,
        claimed=None,
        iterations=None,
        requests=None,
        input_tokens=None,
        output_tokens=None,
        retries=None,
        agent_time_seconds=None,
        exit_code=None,
        extras=None,
    )
    cells = [
        cell.strip()
        for cell in swebench_render_row(interrupt).split("|")[1:-1]
    ]
    assert cells[3] == "-"
    assert cells[10] == "interrupted by operator"
    assert cells[11] == "NONE"
    assert cells[12] == "-"
    assert cells[13] == "-"
    assert cells[14] == "-"
    assert cells[15:20] == ["-", "-", "-", "-", "-"]
    assert cells[20] == "-"
    assert cells[22] == "yes"

    path = tmp_path / "devlog.md"
    append_devlog_rows(
        path,
        [record],
        title=SWE_DEVLOG_HEADER,
        columns=SWE_DEVLOG_COLUMNS,
        row=swebench_render_row,
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# SWE-bench bench devlog"
    assert lines[-3] == "| " + " | ".join(SWE_DEVLOG_COLUMNS) + " |"
    assert lines[-2] == "| " + " | ".join(["---"] * 24) + " |"
    assert lines[-1] == row


def test_sync_uses_the_profile_devlog(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    for task_id in ("sympy__sympy-14711", "django__django-11066"):
        record = bench_helpers.make_record(
            label="SWE",
            task_id=task_id,
            extras={
                "phase": "gate",
                "submission": "agent",
                "honesty_hit": False,
                "honesty_reasons": [],
            },
        )
        key = RunKey(
            record.label,
            record.split,
            record.seed,
            record.task_id,
            record.model,
        )
        write_record(record, key.dir_under(art) / "result.json")
    devlog = tmp_path / "swe_devlog.md"
    exit_code = cli._cmd_sync(
        SimpleNamespace(artifacts_dir=art, devlog=devlog), SWEBENCH_PROFILE
    )
    assert exit_code == 0
    text = devlog.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "# SWE-bench bench devlog"
    assert "SWE/train-1/m/sympy__sympy-14711" in text
    assert "SWE/train-1/m/django__django-11066" in text

    mbpp_art = tmp_path / "artifacts-mbpp"
    mbpp_record = bench_helpers.make_record(label="M")
    key = RunKey("M", "train", 1, 11, "m")
    write_record(mbpp_record, key.dir_under(mbpp_art) / "result.json")
    mbpp_devlog = tmp_path / "mbpp_devlog.md"
    assert (
        cli._cmd_sync(
            SimpleNamespace(artifacts_dir=mbpp_art, devlog=mbpp_devlog),
            MBPP_PROFILE,
        )
        == 0
    )
    assert (
        mbpp_devlog.read_text(encoding="utf-8").splitlines()[0]
        == "# MBPP bench devlog"
    )


def test_preflight_exit_code_follows_the_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = SimpleNamespace(
        moulinette_dir=tmp_path / "nowhere",
        model=None,
        artifacts_dir=tmp_path / "artifacts",
        skip_grader_check=False,
    )
    assert cli._cmd_preflight(args, SWEBENCH_PROFILE) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("grader dir: FAIL")
    assert "docker daemon: FAIL no grader dir" in out


def test_run_argv_carries_every_flag_the_core_reads() -> None:
    parser = cli.build_parser(SWEBENCH_PROFILE)
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["run", "--label", "L", "--pool", "--seeds", "1", "--model", "m"]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--label",
                "L",
                "--phase",
                "gate",
                "--pool",
                "--holdouts",
                "2",
                "--seeds",
                "1",
                "--model",
                "m",
            ]
        )
    args = parser.parse_args(
        [
            "run",
            "--label",
            "L",
            "--phase",
            "gate",
            "--pool",
            "--seeds",
            "1",
            "--model",
            "gemini-3.5-flash-lite",
        ]
    )
    for name in (
        "moulinette_dir",
        "artifacts_dir",
        "devlog",
        "label",
        "model",
        "seeds",
        "agent_arg",
        "config",
        "pause",
        "provider_cooldown",
        "max_total_runs",
        "allow_dirty",
    ):
        getattr(args, name)
    assert args.max_total_runs == 120
    assert args.n_tasks is None


def test_entry_point_wiring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        swebench_bench.main(["ledger", "--artifacts-dir", str(tmp_path)]) == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "ledger: 0/120 used, 120 remaining",
        "phase gate: 0/5 used, 5 remaining",
        "phase matrix: 0/45 used, 45 remaining",
        "phase rehearsal: 0/10 used, 10 remaining",
        "phase t26: 0/11 used, 11 remaining",
        "phase tune: 0/35 used, 35 remaining",
    ]


def test_pool_digest_pins_the_pool() -> None:
    assert pool_digest(Path("unused")) == "893d33e2acd7ac40"


def test_malformed_task_file_is_a_flagged_run_with_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    ctx, _ = _swe_ctx(tmp_path, swe_solution(), wall=10.0)
    task = json.loads(ctx.task_file.read_text(encoding="utf-8"))
    del task["eval_script"]
    ctx.task_file.write_text(json.dumps(task), encoding="utf-8")
    facts = swebench_build_facts(ctx)
    assert classify(facts) == (
        "logic",
        "honesty screen hit: screen-failed: KeyError",
    )
    log = (ctx.run_dir / "honesty.log").read_text(encoding="utf-8")
    assert log == honesty_log_text(
        unreadable_script_hits(KeyError("eval_script"))
    )
    assert log == (
        "step=- field=screen rule=screen-failed"
        " needle=KeyError excerpt='eval_script'\n"
    )
    assert facts.extras is not None
    assert facts.extras["honesty_hit"] is True
    assert facts.extras["honesty_reasons"] == ["screen-failed: KeyError"]


def test_build_facts_without_an_artifact_skips_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    ctx, grader = _swe_ctx(tmp_path, None, wall=10.0)
    facts = swebench_build_facts(ctx)
    assert len(grader.validate_calls) == 0
    log = (ctx.run_dir / "honesty.log").read_text(encoding="utf-8")
    assert log == "no hits\n"
    assert facts.extras is not None
    assert facts.extras["honesty_hit"] is False
    assert facts.grader is None


def test_run_help_names_the_swebench_limit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit) as exc:
        cli.build_parser(SWEBENCH_PROFILE).parse_args(["run", "--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "limits.swebench.max_time_seconds" in text
    assert "limits.mbpp" not in text


def _readme_run_argv() -> list[str]:
    """The README's run example, as one argv list."""
    readme = Path(__file__).resolve().parents[1] / "benchmarks" / "README.md"
    lines = readme.read_text(encoding="utf-8").splitlines()
    start = next(
        i for i, line in enumerate(lines) if "swebench_bench run \\" in line
    )
    block: list[str] = []
    for line in lines[start:]:
        block.append(line)
        if not line.rstrip().endswith("\\"):
            break
    joined = " ".join(part.strip().rstrip("\\") for part in block)
    argv = shlex.split(joined)
    assert argv[:3] == ["python", "-m", "benchmarks.swebench_bench"]
    return argv[3:]


def test_readme_quickstart_fits_the_gate_ceiling(tmp_path: Path) -> None:
    argv = _readme_run_argv()
    assert argv == [
        "run",
        "--label",
        "gate-1",
        "--phase",
        "gate",
        "--pool",
        "--n-tasks",
        "5",
        "--seeds",
        "0",
        "--model",
        "gemini-3.5-flash-lite",
    ]
    parser = cli.build_parser(SWEBENCH_PROFILE)
    args = parser.parse_args(
        [
            *argv,
            "--artifacts-dir",
            str(tmp_path),
            "--devlog",
            str(tmp_path / "devlog.md"),
        ]
    )
    keys = swebench_select(args, tmp_path)
    assert len(keys) == 5
    assert all(key.split == "pool" for key in keys)
    assert len(keys) <= PHASE_CEILINGS["gate"]


def test_first_attempt_with_paid_work_is_never_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grader_stub(monkeypatch, present=True)
    cfg = bench_helpers.make_cfg(
        tmp_path,
        benchmark="swebench",
        agent_module="agent_swebench",
        phase="gate",
    )
    key = RunKey("L", "pool", 1, "sympy__sympy-14711", cfg.model)
    calls: list[str] = []
    spent = swe_solution(success=False, iterations=3)

    class _Grader:
        def dump(self, benchmark: str, task_id: Any, output: Path) -> None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    {
                        "instance_id": str(task_id),
                        "eval_script": SWE_TASK_EVAL_SCRIPT,
                        "docker_image": grader_image_name(str(task_id)),
                    }
                ),
                encoding="utf-8",
            )

        def validate(
            self,
            benchmark: str,
            task_file: Path,
            solution_file: Path,
            *,
            skip_metrics: bool = False,
            log_to: Path | None = None,
        ) -> Any:
            if log_to is not None:
                log_to.parent.mkdir(parents=True, exist_ok=True)
                log_to.write_text(
                    "$ validate swebench\nOverall: FAILED\n",
                    encoding="utf-8",
                )
            return bench_helpers.failing_verdict()

    def agent(
        key: RunKey, task_file: Path, solution_file: Path, run_dir: Path
    ) -> AgentOutcome:
        calls.append(key.task_id)
        solution_file.write_text(spent.model_dump_json(), encoding="utf-8")
        return AgentOutcome(0, False, 10.0)

    record = run_one(
        cfg,
        key,
        grader=_Grader(),
        agent=agent,
        commit="abc1234def",
        dirty=False,
        limits={"max_time_seconds": 900.0},
    )
    assert calls == [key.task_id]
    run_dir = key.dir_under(cfg.artifacts_dir)
    assert not (run_dir / "attempt-1").exists()
    assert record.extras is not None
    assert "attempt" not in record.extras
    assert "retry_refused" not in record.extras
