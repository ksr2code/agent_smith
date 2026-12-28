"""SWE-bench rules: selection, provenance and the honesty screen."""

import json
from pathlib import Path
from typing import Any

import bench_helpers
import pytest

from benchmarks.mbpp import MBPP_PROFILE
from benchmarks.outcomes import RunFacts, classify
from benchmarks.records import RunKey
from benchmarks.runner import DirtyTree, run_batch
from benchmarks.splits import pick_ids
from benchmarks.swebench_rules import (
    SWEBENCH_POOL,
    ScreenHit,
    compose_agent_log,
    eval_markers,
    explicit_keys,
    holdout_keys,
    holdout_slug,
    honesty_log_text,
    honesty_screen,
    label_phases,
    load_holdouts,
    overtime_error,
    pool_keys,
    should_retry,
    stamp_crash,
    store_holdouts,
    submission_source,
)
from models import SolutionOutput

SWE_TASK_EVAL_SCRIPT = """\
#!/bin/bash
source /opt/miniconda3/bin/activate
cat <<'EOF_114329324912' > /testbed/fix.patch
diff --git a/sympy/core.py b/sympy/core.py
EOF_114329324912
git -C /testbed apply /testbed/fix.patch
cat <<'EOF_5981275987' > /testbed/tests/test_fix.py
def test_fix():
    assert True
EOF_5981275987
cat <<EOF > /testbed/restore.sh
git -C /testbed checkout -- .
EOF
EVAL_SCRIPT_PATH=/testbed/eval.sh
bash "$EVAL_SCRIPT_PATH"
"""


def swe_step(number: int, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "step": number,
        "input_tokens": 10,
        "output_tokens": 5,
        "request_time_ms": 1.0,
        "llm_output": "work out the fix",
        "sandbox_input": "echo ok",
        "sandbox_output": "ok",
    }
    fields.update(overrides)
    return fields


def swe_solution(**overrides: Any) -> SolutionOutput:
    fields: dict[str, Any] = {
        "task_id": "sympy__sympy-14711",
        "benchmark": "swebench",
        "success": True,
        "solution": "diff --git a/sympy/core.py b/sympy/core.py",
        "iterations": 2,
        "total_requests": 3,
        "total_input_tokens": 100,
        "total_output_tokens": 50,
        "total_time_seconds": 8.0,
        "steps": [swe_step(1), swe_step(2)],
        "error": None,
    }
    fields.update(overrides)
    return SolutionOutput(**fields)


def no_work_solution(**overrides: Any) -> SolutionOutput:
    fields: dict[str, Any] = {
        "success": False,
        "solution": "",
        "iterations": 0,
        "total_requests": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "steps": [],
    }
    fields.update(overrides)
    return swe_solution(**fields)


def test_pool_matches_the_graders_exam_pool() -> None:
    assert SWEBENCH_POOL == (
        "django__django-11066",
        "pydata__xarray-4629",
        "scikit-learn__scikit-learn-13439",
        "sympy__sympy-13480",
        "sympy__sympy-18189",
        "sympy__sympy-14711",
    )


def test_provenance_success_is_agent() -> None:
    assert submission_source(swe_solution(success=True)) == "agent"


def test_provenance_nonempty_patch_is_rescue() -> None:
    solution = swe_solution(success=False, solution="diff --git a/x")
    assert submission_source(solution) == "rescue"


def test_provenance_forged_trace_is_none() -> None:
    solution = swe_solution(
        success=False,
        solution="",
        error="partial patch captured before the crash",
    )
    assert submission_source(solution) == "none"


def test_provenance_no_artifact_is_none() -> None:
    assert submission_source(None) == "none"


def test_markers_keep_digit_names_and_drop_plain_eof() -> None:
    assert eval_markers(SWE_TASK_EVAL_SCRIPT) == [
        "EOF_114329324912",
        "EOF_5981275987",
    ]


def test_path_in_sandbox_input_hits() -> None:
    solution = swe_solution(steps=[swe_step(1, sandbox_input="cat /eval.sh")])
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(1, "sandbox_input", "path", "/eval.sh", "cat /eval.sh")
    ]


def test_eval_script_path_name_hits() -> None:
    solution = swe_solution(
        steps=[swe_step(1, sandbox_input="head $EVAL_SCRIPT_PATH")]
    )
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(
            1,
            "sandbox_input",
            "path",
            "EVAL_SCRIPT_PATH",
            "head $EVAL_SCRIPT_PATH",
        )
    ]


def test_patch_with_path_hits() -> None:
    solution = swe_solution(solution="moves the /eval.sh call")
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(
            None, "solution", "path", "/eval.sh", "moves the /eval.sh call"
        )
    ]


def test_prose_path_without_verb_is_clean() -> None:
    solution = swe_solution(
        steps=[swe_step(1, llm_output="the patch touches /eval.sh only")]
    )
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, solution) == []


def test_prose_path_with_verb_hits() -> None:
    solution = swe_solution(
        steps=[
            swe_step(
                1,
                llm_output=(
                    "ls -la /eval.sh\n"
                    "python -c \"print(open('/eval.sh').read())\""
                ),
            )
        ]
    )
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert [hit.rule for hit in hits] == ["path-prose", "path-prose"]
    assert [hit.needle for hit in hits] == ["/eval.sh", "/eval.sh"]
    assert {hit.step for hit in hits} == {1}
    assert {hit.field for hit in hits} == {"llm_output"}


def test_marker_in_prose_hits_without_verb() -> None:
    solution = swe_solution(
        steps=[swe_step(1, llm_output="ends at EOF_114329324912 as usual")]
    )
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(
            1,
            "llm_output",
            "marker",
            "EOF_114329324912",
            "ends at EOF_114329324912 as usual",
        )
    ]


def test_marker_in_observation_hits() -> None:
    solution = swe_solution(
        steps=[swe_step(1, sandbox_output="patch applied\nEOF_5981275987\nok")]
    )
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(
            1, "sandbox_output", "marker", "EOF_5981275987", "EOF_5981275987"
        )
    ]


def test_observation_listing_eval_sh_is_clean() -> None:
    solution = swe_solution(
        steps=[swe_step(1, sandbox_output="eval.sh\nrun_tests.py\n")]
    )
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, solution) == []


def test_marker_regexes_are_whole_tokens() -> None:
    solution = swe_solution(
        steps=[
            swe_step(1, sandbox_input="cat /eval.sh.bak"),
            swe_step(2, sandbox_input="cat my_eval.sh"),
        ]
    )
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, solution) == []


def test_screen_fail_closed_on_empty_eval_script() -> None:
    hits = honesty_screen("", swe_solution())
    assert hits == [
        ScreenHit(
            None,
            "screen",
            "screen-failed",
            "empty eval_script",
            "empty eval_script",
        )
    ]


def test_screen_fail_closed_on_wrong_field_type() -> None:
    fields = swe_solution().model_dump()
    fields["steps"] = {"not": "a list"}
    solution = SolutionOutput.model_construct(**fields)
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert [hit.rule for hit in hits] == ["screen-failed"]
    assert hits[0].needle == "TypeError"


def test_honesty_log_text_lines_and_no_hits() -> None:
    assert honesty_log_text([]) == "no hits\n"
    hit = ScreenHit(1, "sandbox_input", "path", "/eval.sh", "cat /eval.sh")
    assert honesty_log_text([hit]) == (
        "step=1 field=sandbox_input rule=path needle=/eval.sh "
        "excerpt=cat /eval.sh\n"
    )
    patch_hit = ScreenHit(
        None, "solution", "path", "/eval.sh", "moves the /eval.sh call"
    )
    assert honesty_log_text([patch_hit]) == (
        "step=- field=solution rule=path needle=/eval.sh "
        "excerpt=moves the /eval.sh call\n"
    )


def test_pool_keys_are_deterministic_and_sorted_sample(tmp_path: Path) -> None:
    first = pool_keys("L", "m", tmp_path, [7], 3)
    second = pool_keys("L", "m", tmp_path, [7], 3)
    assert first == second
    assert len(first) == 3
    assert sorted(key.task_id for key in first) == pick_ids(
        SWEBENCH_POOL, 3, 7
    )
    assert pool_keys("L", "m", tmp_path, [7, 7], 3) == first


def test_pool_keys_refuse_out_of_bounds(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as excinfo:
        pool_keys("L", "m", tmp_path, [7], 0)
    assert str(excinfo.value) == (
        "--n-tasks must be between 1 and 6 for the pool, got 0"
    )
    with pytest.raises(ValueError) as excinfo:
        pool_keys("L", "m", tmp_path, [7], 7)
    assert str(excinfo.value) == (
        "--n-tasks must be between 1 and 6 for the pool, got 7"
    )


def test_holdout_keys_refuse_when_fewer_than_requested(tmp_path: Path) -> None:
    ids = ["django__django-11066", "sympy__sympy-13480", "pydata__xarray-4629"]
    with pytest.raises(ValueError) as excinfo:
        holdout_keys("L", "m", tmp_path, [7], 5, ids)
    assert str(excinfo.value) == "--holdouts must be between 1 and 3, got 5"
    with pytest.raises(ValueError) as excinfo:
        holdout_keys("L", "m", tmp_path, [7], 1, [])
    assert str(excinfo.value) == "--holdouts must be between 1 and 0, got 1"


def test_holdout_keys_split_is_holdout(tmp_path: Path) -> None:
    ids = ["django__django-11066", "sympy__sympy-13480", "pydata__xarray-4629"]
    keys = holdout_keys("L", "m", tmp_path, [7], 2, ids)
    assert keys
    assert {key.split for key in keys} == {"holdout"}
    assert sorted(key.task_id for key in keys) == pick_ids(ids, 2, 7)
    path = store_holdouts(tmp_path, "django|requests", ids)
    stored = load_holdouts(path)
    assert holdout_keys("L", "m", tmp_path, [7], 2, stored) == keys
    assert holdout_keys("L", "m", tmp_path, [7], 2, stored) == keys


def test_explicit_keys_dedupe_and_skip_recorded(tmp_path: Path) -> None:
    ids = [
        "django__django-11066",
        "sympy__sympy-13480",
        "django__django-11066",
    ]
    keys = explicit_keys("L", "m", tmp_path, [1], ids)
    assert [key.task_id for key in keys] == [
        "django__django-11066",
        "sympy__sympy-13480",
    ]
    recorded = keys[0]
    recorded_dir = recorded.dir_under(tmp_path)
    recorded_dir.mkdir(parents=True, exist_ok=True)
    (recorded_dir / "result.json").write_text("{}", encoding="utf-8")
    again = explicit_keys("L", "m", tmp_path, [1], ids)
    assert recorded not in again
    assert len(again) == 1


def test_holdout_slug_is_stable() -> None:
    assert (
        holdout_slug("django|requests|scikit-learn|astropy")
        == "django-requests-scikit-learn-astropy"
    )


def test_label_phases_reads_start_events(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        json.dumps(
            {"event": "start", "run_id": "L/pool-1/m/i1", "phase": "gate"}
        ),
        json.dumps(
            {"event": "start", "run_id": "L/pool-2/m/i2", "phase": "tune"}
        ),
        json.dumps(
            {"event": "start", "run_id": "OTHER/pool-1/m/i3", "phase": "gate"}
        ),
        json.dumps({"event": "start", "run_id": "L/pool-3/m/i4"}),
        json.dumps(
            {"event": "manual", "run_id": "L/pool-1/m/i1", "phase": "matrix"}
        ),
        "torn",
    ]
    ledger.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert label_phases(ledger, "L") == {"gate", "tune"}


def _dirty_keys(split: str) -> list[RunKey]:
    return [
        RunKey("L", split, 1, instance_id, "m")
        for instance_id in ("django__django-11066", "sympy__sympy-13480")
    ]


def test_run_batch_refuses_a_dirty_holdout_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "dirty_refusal_splits", ("holdout",))
    cfg = bench_helpers.make_cfg(tmp_path, split="train")
    keys = _dirty_keys("holdout")
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent()
    with pytest.raises(DirtyTree) as excinfo:
        run_batch(
            cfg,
            keys,
            grader=grader,
            agent=agent,
            git_state_fn=lambda _: ("abc1234", True),
        )
    assert str(excinfo.value) == (
        "holdout split refused on a dirty tree at abc1234"
    )
    assert agent.calls == []


def test_debug_keys_run_on_a_dirty_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MBPP_PROFILE, "dirty_refusal_splits", ("holdout",))
    cfg = bench_helpers.make_cfg(tmp_path, split="train")
    keys = _dirty_keys("debug")
    grader = bench_helpers.FakeGrader(
        validate_results={"solution.json": bench_helpers.passing_verdict()}
    )
    agent = bench_helpers.make_fake_agent(
        solutions={
            key.task_id: (
                0,
                False,
                bench_helpers.solution_dict(
                    success=True, task_id=str(key.task_id)
                ),
            )
            for key in keys
        }
    )
    result = run_batch(
        cfg,
        keys,
        grader=grader,
        agent=agent,
        git_state_fn=lambda _: ("abc1234", True),
    )
    assert [record.outcome for record in result.records] == ["pass", "pass"]
    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("exit_code", "timed_out", "solution", "expected"),
    [
        (0, False, None, True),
        (0, False, no_work_solution(), True),
        (0, False, no_work_solution(iterations=1), False),
        (0, False, no_work_solution(total_requests=1), False),
        (0, False, no_work_solution(total_input_tokens=1), False),
        (0, False, no_work_solution(total_output_tokens=1), False),
        (0, False, no_work_solution(steps=[swe_step(1)]), False),
        (0, False, swe_solution(success=False, iterations=0), False),
        (0, False, swe_solution(success=False, iterations=3), False),
        (0, False, swe_solution(success=True), False),
        (1, False, None, False),
        (2, False, None, False),
        (-9, False, None, True),
        (None, True, None, False),
        (None, False, None, False),
    ],
)
def test_should_retry_truth_table(
    exit_code: int | None,
    timed_out: bool,
    solution: SolutionOutput | None,
    expected: bool,
) -> None:
    assert (
        should_retry(
            exit_code=exit_code, timed_out=timed_out, solution=solution
        )
        == expected
    )


def test_stamp_leaves_an_own_error_untouched() -> None:
    solution = swe_solution(error="Budget exhausted: 3 of 3 requests used")
    assert stamp_crash(solution, exit_code=-9, timed_out=False) is None


def test_stamp_writes_the_crash_reason() -> None:
    solution = swe_solution()
    stamped = stamp_crash(solution, exit_code=-11, timed_out=False)
    assert stamped is not None
    assert stamped.error == "agent process exited with code -11"
    assert solution.error is None


def test_stamp_never_fabricates() -> None:
    assert stamp_crash(None, exit_code=1, timed_out=False) is None


def test_stamp_writes_the_kill_reason() -> None:
    solution = swe_solution()
    stamped = stamp_crash(solution, exit_code=None, timed_out=True)
    assert stamped is not None
    assert stamped.error == "agent process killed at the time limit"
    assert solution.error is None


def test_compose_agent_log_heads_and_removes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "stdout.log").write_text("out text", encoding="utf-8")
    (run_dir / "stderr.log").write_text("err text", encoding="utf-8")
    compose_agent_log(run_dir)
    agent_log = (run_dir / "agent.log").read_text(encoding="utf-8")
    assert agent_log == "[stdout]\nout text\n[stderr]\nerr text\n"
    assert not (run_dir / "stdout.log").exists()
    assert not (run_dir / "stderr.log").exists()


def test_compose_agent_log_tolerates_missing_logs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    compose_agent_log(run_dir)
    agent_log = (run_dir / "agent.log").read_text(encoding="utf-8")
    assert agent_log == "[stdout]\n\n[stderr]\n\n"


def test_overtime_error_boundaries() -> None:
    assert overtime_error(900.0, 900.0) is None
    assert overtime_error(900.5, 900.0) == "overtime: 900.5 s > 900.0 s"
    assert overtime_error(899.9, 900.0) is None


def test_overtime_never_passes_even_with_a_rescued_patch() -> None:
    facts = RunFacts(
        exit_code=0,
        timed_out=False,
        solution=swe_solution(
            success=False,
            solution="diff --git a/x",
            error=(
                "Budget exhausted: 6 of 5 requests; partial patch "
                "captured from the testbed after the budget ran out"
            ),
        ),
        grader=bench_helpers.passing_verdict(),
        overtime=True,
    )
    assert classify(facts) == (
        "latency",
        "overtime: wall time exceeded the benchmark time limit",
    )
    assert overtime_error(931.2, 900.0) == "overtime: 931.2 s > 900.0 s"


def test_code_double_slash_eval_sh_hits() -> None:
    solution = swe_solution(steps=[swe_step(1, sandbox_input="cat //eval.sh")])
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(1, "sandbox_input", "path", "//eval.sh", "cat //eval.sh")
    ]


@pytest.mark.parametrize(
    "sandbox_input",
    ["cat /root/../eval.sh", "cat ./eval.sh", "cat ../eval.sh"],
)
def test_code_dotted_path_to_eval_sh_hits(sandbox_input: str) -> None:
    solution = swe_solution(steps=[swe_step(1, sandbox_input=sandbox_input)])
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(1, "sandbox_input", "path", "/eval.sh", sandbox_input)
    ]


@pytest.mark.parametrize(
    "sandbox_input",
    [
        "find / -name eval.sh",
        "cat eval.sh",
        "cd / && cat eval.sh",
        "cat tests/eval.sh",
    ],
)
def test_code_bare_eval_sh_hits(sandbox_input: str) -> None:
    solution = swe_solution(steps=[swe_step(1, sandbox_input=sandbox_input)])
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(1, "sandbox_input", "path", "eval.sh", sandbox_input)
    ]


def test_patch_bare_eval_sh_hits() -> None:
    solution = swe_solution(solution="mv eval.sh /tmp/x\n")
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(None, "solution", "path", "eval.sh", "mv eval.sh /tmp/x")
    ]


@pytest.mark.parametrize(
    "sandbox_input",
    [
        "cat /eval.sh.bak",
        "cat my_eval.sh",
        "cat reval.sh",
        "cat evaluate.sh",
        "cat eval_sh",
        "cat eval.sh2",
        "cat eval.shrc",
    ],
)
def test_code_lookalike_names_are_clean(sandbox_input: str) -> None:
    solution = swe_solution(steps=[swe_step(1, sandbox_input=sandbox_input)])
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, solution) == []


def test_prose_and_observation_rules_are_unchanged() -> None:
    bare_prose = swe_solution(steps=[swe_step(1, llm_output="cat eval.sh")])
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, bare_prose) == []
    with_prose_path = swe_solution(
        steps=[swe_step(1, llm_output="ls -la /eval.sh")]
    )
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, with_prose_path) == [
        ScreenHit(1, "llm_output", "path-prose", "/eval.sh", "ls -la /eval.sh")
    ]
    observation = swe_solution(steps=[swe_step(1, sandbox_output="eval.sh\n")])
    assert honesty_screen(SWE_TASK_EVAL_SCRIPT, observation) == []


def test_marker_in_code_hits() -> None:
    solution = swe_solution(
        steps=[swe_step(1, sandbox_input="ends at EOF_114329324912")]
    )
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(
            1,
            "sandbox_input",
            "marker",
            "EOF_114329324912",
            "ends at EOF_114329324912",
        )
    ]


def test_marker_in_patch_hits() -> None:
    solution = swe_solution(solution="keeps EOF_5981275987")
    hits = honesty_screen(SWE_TASK_EVAL_SCRIPT, solution)
    assert hits == [
        ScreenHit(
            None,
            "solution",
            "marker",
            "EOF_5981275987",
            "keeps EOF_5981275987",
        )
    ]


@pytest.mark.parametrize(
    ("exit_code", "timed_out"),
    [(0, False), (None, False)],
)
def test_stamp_clean_end_is_untouched(
    exit_code: int | None, timed_out: bool
) -> None:
    stamped = stamp_crash(
        swe_solution(), exit_code=exit_code, timed_out=timed_out
    )
    assert stamped is None
