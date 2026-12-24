"""Summary stats, target lines and A/B comparison over bench records."""

import bench_helpers
import pytest

from benchmarks import report


def test_wilson_interval_known_values() -> None:
    low, high = report.wilson_interval(38, 40)
    assert low == pytest.approx(0.835, abs=1e-3)
    assert high == pytest.approx(0.986, abs=1e-3)
    assert report.wilson_interval(0, 0) == (0.0, 0.0)


def test_percentile_uses_nearest_rank() -> None:
    assert report.percentile(list(range(1, 41)), 95) == 38.0
    assert report.percentile([1, 2, 3, 4], 50) == 2.0
    assert report.percentile([], 95) == 0.0


def test_summarize_counts_every_family() -> None:
    records = [
        bench_helpers.make_record(
            task_id=11,
            outcome="pass",
            final_checks=3,
            final_rejections=1,
            false_rejections=0,
        ),
        bench_helpers.make_record(
            task_id=12,
            outcome="logic",
            claimed=True,
            grader="FAILED",
            grader_correctness=False,
            grader_metrics_valid=True,
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
        bench_helpers.make_record(
            task_id=13,
            outcome="provider",
            claimed=False,
            grader="NONE",
            grader_correctness=None,
            grader_metrics_valid=None,
            agent_error="LLM generation failed: 429",
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
        bench_helpers.make_record(
            task_id=14,
            outcome="infra",
            claimed=None,
            grader="NONE",
            grader_correctness=None,
            grader_metrics_valid=None,
            detail="dump failed: no net",
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
    ]
    summary = report.summarize(records)
    assert summary["runs"] == 4
    assert summary["outcomes"] == {
        "pass": 1,
        "logic": 1,
        "budget": 0,
        "latency": 0,
        "crash": 0,
        "provider": 1,
        "infra": 1,
    }
    assert summary["pass_rate"] == 0.25
    final = summary["final_check"]
    assert final["recovered"] == 1
    assert final["false_rejections"] == 0
    assert summary["grader_disagreements"]["overclaims"] == 1


def test_render_summary_names_targets() -> None:
    records = [
        bench_helpers.make_record(task_id=11, outcome="pass"),
        bench_helpers.make_record(
            task_id=12,
            outcome="logic",
            claimed=True,
            grader="FAILED",
            grader_correctness=False,
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
        bench_helpers.make_record(
            task_id=13,
            outcome="provider",
            claimed=False,
            grader="NONE",
            grader_correctness=None,
            grader_metrics_valid=None,
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
        bench_helpers.make_record(
            task_id=14,
            outcome="infra",
            claimed=None,
            grader="NONE",
            grader_correctness=None,
            grader_metrics_valid=None,
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
    ]
    text = report.render_summary(report.summarize(records))
    assert "Pass: 1/4 = 25.0%" in text
    assert "target >=80%: NOT met" in text
    assert "p95 <= 100 s:" in text
    assert "# Bench report — L" in text
    assert "- Model: m —" in text
    assert "abc1234def" in text


def test_false_rejections_none_when_not_evaluated() -> None:
    record = bench_helpers.make_record(
        final_checks=None,
        final_rejections=0,
        final_check_ms=[],
        false_rejections=None,
    )
    summary = report.summarize([record])
    assert summary["final_check"]["false_rejections"] is None
    text = report.render_summary(summary)
    assert "false rejections not evaluated" in text


def test_excluding_infra_line_carries_its_own_verdict() -> None:
    records = [
        bench_helpers.make_record(task_id=11, outcome="pass"),
        bench_helpers.make_record(task_id=12, outcome="pass"),
        bench_helpers.make_record(task_id=13, outcome="pass"),
        bench_helpers.make_record(
            task_id=14,
            outcome="infra",
            claimed=None,
            grader="NONE",
            grader_correctness=None,
            grader_metrics_valid=None,
            final_checks=None,
            final_rejections=0,
            final_check_ms=[],
            false_rejections=None,
        ),
    ]
    text = report.render_summary(report.summarize(records))
    assert "Pass: 3/4 = 75.0%" in text
    assert "Pass excluding infra: 3/3 = 100.0%" in text
    assert "target >=80%: NOT met" in text
    assert (
        "Pass excluding infra: 3/3 = 100.0% (95% CI 0.438–1.000) — "
        "target >=80%: met" in text
    )


def test_an_empty_label_is_not_evaluated() -> None:
    text = report.render_summary(report.summarize([]))
    assert "Pass: 0/0 — target >=80%: not evaluated" in text
    assert "Pass excluding infra: 0/0 — target >=80%: not evaluated" in text
    assert "Wall time (harness, s): - — p95 <= 100 s: not evaluated" in text
    assert "Tokens in: median - |" in text
    assert "Requests: median - |" in text
    assert "NOT met" not in text
    assert "met" not in text


def test_compare_warns_when_the_arms_differ_in_model() -> None:
    arm_a = [bench_helpers.make_record(label="A", model="m1")]
    arm_b = [bench_helpers.make_record(label="B", model="m2")]
    comparison = report.compare(arm_a, arm_b)
    assert comparison["same_model"] is False
    assert comparison["same_split"] is True
    text = report.render_comparison(comparison)
    assert "WARNING: Arms: model identical — no; split identical — yes" in text


def test_compare_identical_arms_are_not_warned() -> None:
    arm_a = [bench_helpers.make_record(label="A")]
    arm_b = [bench_helpers.make_record(label="B")]
    comparison = report.compare(arm_a, arm_b)
    assert comparison["same_model"] is True
    assert comparison["same_split"] is True
    text = report.render_comparison(comparison)
    assert "- Arms: model identical — yes; split identical — yes" in text
    assert "WARNING" not in text


def test_compare_pairs_by_seed_and_task() -> None:
    arm_a = [
        bench_helpers.make_record(
            label="A",
            seed=1,
            task_id=11,
            outcome="pass",
            input_tokens=100,
            output_tokens=50,
            requests=3,
            wall_seconds=10.0,
        ),
        bench_helpers.make_record(
            label="A",
            seed=1,
            task_id=12,
            outcome="pass",
            input_tokens=120,
            output_tokens=40,
            requests=4,
            wall_seconds=12.0,
        ),
        bench_helpers.make_record(
            label="A",
            seed=2,
            task_id=99,
            outcome="logic",
            claimed=True,
            grader="FAILED",
        ),
    ]
    arm_b = [
        bench_helpers.make_record(
            label="B",
            seed=1,
            task_id=11,
            outcome="pass",
            input_tokens=110,
            output_tokens=45,
            requests=3,
            wall_seconds=11.0,
        ),
        bench_helpers.make_record(
            label="B",
            seed=1,
            task_id=12,
            outcome="logic",
            claimed=True,
            grader="FAILED",
            grader_correctness=False,
            input_tokens=130,
            output_tokens=35,
            requests=5,
            wall_seconds=13.0,
        ),
        bench_helpers.make_record(
            label="B",
            seed=3,
            task_id=21,
            outcome="pass",
        ),
    ]
    comparison = report.compare(arm_a, arm_b)
    assert comparison["paired"] == 2
    assert comparison["both_pass"] == 1
    assert comparison["only_a"] == 1
    assert comparison["only_b"] == 0
    assert comparison["neither"] == 0
    # The medians come from the two pairs only: (1, 99) in A and
    # (3, 21) in B have no counterpart.
    assert (comparison["unmatched_a"], comparison["unmatched_b"]) == (1, 1)
    assert comparison["medians"]["a"]["input_tokens"] == 110.0
    assert comparison["medians"]["b"]["wall_seconds"] == 12.0
    text = report.render_comparison(comparison)
    assert "# Bench comparison — A vs B" in text
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| ") and "---" not in line and "seed" not in line
    ]
    assert len(rows) == 2
    assert rows[0].startswith("| 1 | 11 |")
    assert "pass" in rows[0] and "logic" not in rows[0]
    assert rows[1].startswith("| 1 | 12 |")
    assert "pass" in rows[1] and "logic" in rows[1]


def test_unknown_probes_are_reported_as_coverage() -> None:
    # Catches: an undecided recheck leaving the report's false-rejection
    # count looking complete.
    clean = bench_helpers.make_record(false_rejections=1)
    her = bench_helpers.make_record(
        false_rejections=0, false_rejection_unknown=1
    )
    another = bench_helpers.make_record(
        false_rejections=0, false_rejection_unknown=2, task_id=12
    )
    other = bench_helpers.make_record(task_id=12)
    summary = report.summarize([her])
    assert summary["final_check"]["false_rejections"] == 0
    assert summary["final_check"]["false_rejection_unknown"] == 1
    assert "false rejections 0 (1 unknown)" in report.render_summary(summary)
    summed = report.summarize([her, another, clean])
    assert summed["final_check"]["false_rejection_unknown"] == 3
    compared = report.compare([clean], [her])
    assert compared["final_check"]["a"]["false_rejection_unknown"] == 0
    assert compared["final_check"]["b"]["false_rejection_unknown"] == 1
    text = report.render_comparison(compared)
    assert "false rejections 1\n" in text
    assert "false rejections 0 (1 unknown)" in text
    mixed = report.compare([clean, other], [her, another])
    assert mixed["final_check"]["b"]["false_rejection_unknown"] == 3
    assert mixed["duplicates_b"] == 0


def test_compare_summarizes_the_matched_runs_only() -> None:
    # Catches: a run without a counterpart in the other arm moving the
    # medians and the final-check counts away from the pairs.
    common_a = bench_helpers.make_record(label="A", wall_seconds=1.0)
    common_b = bench_helpers.make_record(label="B", wall_seconds=1.0)
    lone = bench_helpers.make_record(label="A", task_id=12, wall_seconds=99.0)
    comparison = report.compare([common_a, lone], [common_b])
    assert comparison["medians"]["a"]["wall_seconds"] == 1.0
    assert comparison["medians"]["b"]["wall_seconds"] == 1.0
    assert comparison["final_check"]["a"]["rejections"] == 1
    assert (comparison["unmatched_a"], comparison["unmatched_b"]) == (1, 0)
    text = report.render_comparison(comparison)
    assert (
        "Pairs: 1 (unmatched: A 1, B 0; duplicate keys dropped: A 0, B 0)"
        in text
    )
    assert "WARNING" not in text


def test_equal_arms_report_no_unmatched_or_duplicate_runs() -> None:
    # Catches: the pair bookkeeping counting phantom unmatched or
    # duplicate runs when the two arms match exactly.
    lone_a = bench_helpers.make_record(label="A", wall_seconds=1.0)
    lone_b = bench_helpers.make_record(label="B", wall_seconds=1.0)
    comparison = report.compare([lone_a], [lone_b])
    assert (
        comparison["unmatched_a"],
        comparison["unmatched_b"],
        comparison["duplicates_a"],
        comparison["duplicates_b"],
    ) == (0, 0, 0, 0)
    lines = report.render_comparison(comparison).splitlines()
    assert (
        "- Pairs: 1 (unmatched: A 0, B 0; "
        "duplicate keys dropped: A 0, B 0) — both pass 1 | "
        "only A 0 | only B 0 | neither 0"
    ) in lines


def test_compare_flags_a_repeated_key() -> None:
    # Catches: two records of one run silently collapsing into one pair.
    first = bench_helpers.make_record(label="A", wall_seconds=5.0)
    again = bench_helpers.make_record(label="A", wall_seconds=50.0)
    other = bench_helpers.make_record(label="B", wall_seconds=5.0)
    comparison = report.compare([first, again], [other])
    assert comparison["duplicates_a"] == 1
    assert comparison["medians"]["a"]["wall_seconds"] == 50.0
    text = report.render_comparison(comparison)
    assert (
        "WARNING: - Pairs: 1 (unmatched: A 0, B 0; "
        "duplicate keys dropped: A 1, B 0)" in text
    )


def test_compare_flags_a_mixed_arm() -> None:
    # Catches: two arms that each mix the same two models reading as one.
    arm_a = [
        bench_helpers.make_record(label="A", model="m1"),
        bench_helpers.make_record(label="A", task_id=12, model="m2"),
    ]
    arm_b = [
        bench_helpers.make_record(label="B", model="m1"),
        bench_helpers.make_record(label="B", task_id=12, model="m2"),
    ]
    comparison = report.compare(arm_a, arm_b)
    assert comparison["same_model"] is False
    assert "WARNING: Arms: model identical — no" in (
        report.render_comparison(comparison)
    )
