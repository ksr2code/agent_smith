"""Summary statistics, target lines and A/B comparison for records."""

import math
import statistics
from collections.abc import Callable, Sequence
from typing import cast

from benchmarks.outcomes import CATEGORIES
from benchmarks.records import RunRecord

TARGET_PASS_RATE = 0.80
TARGET_P95_WALL_S = 100.0


def wilson_interval(
    successes: int, n: int, z: float = 1.96
) -> tuple[float, float]:
    """The Wilson score interval; (0.0, 0.0) when there are no runs."""
    if n == 0:
        return (0.0, 0.0)
    phat = successes / n
    denominator = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denominator
    margin = (
        z
        * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
        / denominator
    )
    return (centre - margin, centre + margin)


def percentile(values: Sequence[float], p: float) -> float:
    """The nearest-rank percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    rank = max(math.ceil(p / 100 * len(values)), 1)
    return float(sorted(values)[rank - 1])


def stats(values: Sequence[float]) -> dict[str, float]:
    """Median, mean and max; zeros for an empty sequence."""
    if not values:
        return {"median": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "median": float(statistics.median(values)),
        "mean": float(statistics.fmean(values)),
        "max": float(max(values)),
    }


def summarize(
    records: Sequence[RunRecord],
    targets: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Every reported family over one label's records, targets included."""
    if targets is None:
        targets = (TARGET_PASS_RATE, TARGET_P95_WALL_S)
    target_rate, target_p95 = targets
    outcomes = {name: 0 for name in CATEGORIES}
    passes = 0
    for record in records:
        outcomes[record.outcome] += 1
        if record.outcome == "pass":
            passes += 1
    runs = len(records)
    rate = passes / runs if runs else 0.0
    kept = [r for r in records if r.outcome != "infra"]
    rate_kept = passes / len(kept) if kept else 0.0
    walls = [r.wall_seconds for r in records]
    p95 = percentile(walls, 95)
    wall_stats = stats(walls)
    wall_stats["p95"] = p95
    requests = _numbers([r.requests for r in records])
    return {
        "label": records[0].label if records else "",
        "model": records[0].model if records else "",
        "final_check": _final_check_stats(records),
        "split": sorted({r.split for r in records}),
        "seeds": sorted({r.seed for r in records}),
        "n_tasks": len({r.task_id for r in records}),
        "commits": sorted({r.commit for r in records}),
        "dirty": any(r.dirty for r in records),
        "runs": runs,
        "outcomes": outcomes,
        "pass_rate": rate,
        "pass_rate_ci95": wilson_interval(passes, runs),
        "runs_excluding_infra": len(kept),
        "pass_rate_excluding_infra": rate_kept,
        "targets": {
            "pass_rate": target_rate,
            "p95_wall_s": target_p95,
            "pass_rate_met": rate >= target_rate,
            "p95_met": p95 <= target_p95,
        },
        "input_tokens": stats(_numbers([r.input_tokens for r in records])),
        "output_tokens": stats(_numbers([r.output_tokens for r in records])),
        "requests": {
            "median": _median(requests),
            "max": max(requests, default=0.0),
            "total": int(sum(requests)),
        },
        "retries_total": sum(
            r.retries for r in records if r.retries is not None
        ),
        "wall_seconds": wall_stats,
        "agent_time_seconds": stats(
            _numbers([r.agent_time_seconds for r in records])
        ),
        "grader_disagreements": {
            "overclaims": sum(
                1
                for r in records
                if r.claimed is True and r.grader == "FAILED"
            ),
            "underclaims": sum(
                1
                for r in records
                if r.claimed is False and r.grader == "PASSED"
            ),
        },
        "dataset_digests": sorted(
            {r.dataset_digest for r in records if r.dataset_digest}
        ),
    }


def final_check_section(summary: dict[str, object]) -> str:
    """The report's final-check line for one label."""
    final = cast("dict[str, object]", summary["final_check"])
    return (
        f"- Final check: {final['checks']} checks | "
        f"{final['rejections']} rejections "
        f"in {final['runs_with_rejection']} runs | "
        f"recovered {final['recovered']} | "
        f"false rejections {_false_text(final['false_rejections'])}"
        f"{_unknown_text(final['false_rejection_unknown'])} | "
        f"infra failures {final['infra_failures']} | "
        f"median {cast('float', final['duration_ms_median']):.1f} ms"
    )


_DEFAULT_FINAL_CHECK_SECTION = final_check_section


def render_summary(
    summary: dict[str, object],
    final_check_section: Callable[[dict[str, object]], str] | None = None,
) -> str:
    """The human-readable bench report for one label."""
    section = (
        _DEFAULT_FINAL_CHECK_SECTION
        if final_check_section is None
        else final_check_section
    )
    final = cast("dict[str, object]", summary["final_check"])
    outcomes = cast("dict[str, int]", summary["outcomes"])
    targets = cast("dict[str, object]", summary["targets"])
    walls = cast("dict[str, float]", summary["wall_seconds"])
    agent = cast("dict[str, float]", summary["agent_time_seconds"])
    tokens_in = cast("dict[str, float]", summary["input_tokens"])
    tokens_out = cast("dict[str, float]", summary["output_tokens"])
    requests = cast("dict[str, float]", summary["requests"])
    disagreements = cast("dict[str, int]", summary["grader_disagreements"])
    ci = cast("tuple[float, float]", summary["pass_rate_ci95"])
    runs = cast("int", summary["runs"])
    kept = cast("int", summary["runs_excluding_infra"])
    passes = outcomes["pass"]
    ci_kept = wilson_interval(passes, kept)
    dirty = " (dirty)" if summary["dirty"] else ""
    evaluated = runs > 0
    target_rate = cast("float", targets["pass_rate"])
    target_p95 = cast("float", targets["p95_wall_s"])
    if evaluated:
        wall_line = (
            f"- Wall time (harness, s): median {walls['median']:.1f} | "
            f"p95 {walls['p95']:.1f} | max {walls['max']:.1f} — "
            f"p95 <= {target_p95:.0f} s: {_met(bool(targets['p95_met']))}"
        )
    else:
        wall_line = (
            f"- Wall time (harness, s): - — "
            f"p95 <= {target_p95:.0f} s: not evaluated"
        )
    lines = [
        f"# Bench report — {summary['label']}",
        (
            f"- Model: {summary['model']} — final check: "
            f"{_joined(final['arm'])} — split: {_joined(summary['split'])}"
            f" — seeds: {_joined(summary['seeds'])} — "
            f"tasks: {summary['n_tasks']}"
        ),
        f"- Commit: {_joined(summary['commits'])}{dirty}",
        (
            f"- Runs: {runs} — pass {outcomes['pass']}, "
            f"logic {outcomes['logic']}, budget {outcomes['budget']}, "
            f"latency {outcomes['latency']}, crash {outcomes['crash']}, "
            f"provider {outcomes['provider']}, infra {outcomes['infra']}"
        ),
        _pass_line(
            "Pass",
            passes,
            runs,
            ci,
            bool(targets["pass_rate_met"]),
            target_rate,
        ),
        _pass_line(
            "Pass excluding infra",
            passes,
            kept,
            ci_kept,
            bool(kept and passes / kept >= target_rate),
            target_rate,
        ),
        wall_line,
        (
            f"- Agent time (s): median {agent['median']:.1f} | "
            f"max {agent['max']:.1f}"
        ),
        (
            f"- Tokens in: median "
            f"{_median_text(tokens_in['median'], evaluated)} | "
            f"mean {tokens_in['mean']:.0f} | max {tokens_in['max']:.0f} — "
            f"out: median "
            f"{_median_text(tokens_out['median'], evaluated)} | "
            f"mean {tokens_out['mean']:.0f} | max {tokens_out['max']:.0f}"
        ),
        (
            f"- Requests: median "
            f"{_median_text(requests['median'], evaluated)} | "
            f"max {requests['max']:.0f} | total {requests['total']:.0f} — "
            f"retries {summary['retries_total']}"
        ),
        section(summary),
        (
            f"- Grader disagreements: "
            f"over-claims {disagreements['overclaims']} | "
            f"under-claims {disagreements['underclaims']}"
        ),
    ]
    return "\n".join(lines)


def compare(
    a: Sequence[RunRecord], b: Sequence[RunRecord]
) -> dict[str, object]:
    """Pair the two arms' runs by (seed, task_id) and count the results."""
    keys_a = {(r.seed, r.task_id): r for r in a}
    keys_b = {(r.seed, r.task_id): r for r in b}
    shared = sorted(set(keys_a) & set(keys_b))
    paired_a = [keys_a[key] for key in shared]
    paired_b = [keys_b[key] for key in shared]
    same_model = _same_single({r.model for r in a}, {r.model for r in b})
    same_split = _same_single({r.split for r in a}, {r.split for r in b})
    pairs: list[dict[str, object]] = []
    both_pass = only_a = only_b = neither = 0
    for seed, task_id in shared:
        cell_a = _pair_cell(keys_a[(seed, task_id)])
        cell_b = _pair_cell(keys_b[(seed, task_id)])
        pairs.append(
            {"seed": seed, "task_id": task_id, "a": cell_a, "b": cell_b}
        )
        a_pass = cell_a["outcome"] == "pass"
        b_pass = cell_b["outcome"] == "pass"
        if a_pass and b_pass:
            both_pass += 1
        elif a_pass:
            only_a += 1
        elif b_pass:
            only_b += 1
        else:
            neither += 1
    return {
        "label_a": a[0].label if a else "",
        "label_b": b[0].label if b else "",
        "same_model": same_model,
        "same_split": same_split,
        "paired": len(pairs),
        "unmatched_a": sum(1 for r in a if (r.seed, r.task_id) not in keys_b),
        "unmatched_b": sum(1 for r in b if (r.seed, r.task_id) not in keys_a),
        "duplicates_a": len(a) - len(keys_a),
        "duplicates_b": len(b) - len(keys_b),
        "both_pass": both_pass,
        "only_a": only_a,
        "only_b": only_b,
        "neither": neither,
        "pairs": pairs,
        "medians": {"a": _arm_medians(paired_a), "b": _arm_medians(paired_b)},
        "final_check": {
            "a": _arm_final_check(paired_a),
            "b": _arm_final_check(paired_b),
        },
    }


def _same_single(values_a: set[str], values_b: set[str]) -> bool:
    """True when both sides hold one and the same value, or none."""
    return values_a == values_b and len(values_a) <= 1


def _pairs_line(cmp: dict[str, object]) -> str:
    """The pair counts, naming the runs the medians leave out."""
    duplicates_a = cast("int", cmp["duplicates_a"])
    duplicates_b = cast("int", cmp["duplicates_b"])
    line = (
        f"- Pairs: {cmp['paired']} (unmatched: A {cmp['unmatched_a']}, "
        f"B {cmp['unmatched_b']}; duplicate keys dropped: A {duplicates_a}, "
        f"B {duplicates_b}) — both pass {cmp['both_pass']} | "
        f"only A {cmp['only_a']} | only B {cmp['only_b']} | "
        f"neither {cmp['neither']}"
    )
    return f"WARNING: {line}" if duplicates_a or duplicates_b else line


def render_comparison(cmp: dict[str, object]) -> str:
    """The human-readable A/B comparison, one table row per pair."""
    pairs = cast("list[dict[str, object]]", cmp["pairs"])
    medians = cast("dict[str, dict[str, float]]", cmp["medians"])
    final = cast("dict[str, dict[str, object]]", cmp["final_check"])
    same_model = cast("bool", cmp["same_model"])
    same_split = cast("bool", cmp["same_split"])
    arms = (
        f"Arms: model identical — {_yes_no(same_model)}; "
        f"split identical — {_yes_no(same_split)}"
    )
    prefix = "- " if same_model and same_split else "WARNING: "
    lines = [
        f"# Bench comparison — {cmp['label_a']} vs {cmp['label_b']}",
        f"{prefix}{arms}",
        _pairs_line(cmp),
        (
            f"- Median input tokens: A "
            f"{medians['a']['input_tokens']:.0f} | "
            f"B {medians['b']['input_tokens']:.0f}"
        ),
        (
            f"- Median requests: A {medians['a']['requests']:.0f} | "
            f"B {medians['b']['requests']:.0f}"
        ),
        (
            f"- Median wall (s): A {medians['a']['wall_seconds']:.1f} | "
            f"B {medians['b']['wall_seconds']:.1f}"
        ),
        (
            f"- Median final check (ms): A "
            f"{medians['a']['final_check_ms']:.1f} | "
            f"B {medians['b']['final_check_ms']:.1f}"
        ),
        _arm_final_line("A", final["a"]),
        _arm_final_line("B", final["b"]),
        "",
        f"| seed | task | {cmp['label_a']} | {cmp['label_b']} |",
        "| --- | --- | --- | --- |",
    ]
    lines.extend(_pair_row(pair) for pair in pairs)
    return "\n".join(lines)


def _numbers(values: list[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None]


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.median(values))


def _final_check_stats(records: Sequence[RunRecord]) -> dict[str, object]:
    with_log = [r for r in records if r.final_checks is not None]
    false_values = [
        r.false_rejections for r in records if r.false_rejections is not None
    ]
    durations = [float(ms) for r in records for ms in r.final_check_ms]
    return {
        "arm": sorted({r.final_check for r in records}),
        "runs_with_log": len(with_log),
        "checks": sum(int(r.final_checks or 0) for r in with_log),
        "rejections": sum(r.final_rejections for r in records),
        "runs_with_rejection": sum(
            1 for r in records if r.final_rejections >= 1
        ),
        "recovered": sum(
            1
            for r in with_log
            if r.final_rejections >= 1 and r.outcome == "pass"
        ),
        "false_rejections": sum(false_values) if false_values else None,
        "false_rejection_unknown": sum(
            r.false_rejection_unknown for r in records
        ),
        "infra_failures": sum(r.final_infra_failures for r in records),
        "duration_ms_median": _median(durations),
    }


def _pass_line(
    name: str,
    passes: int,
    runs: int,
    ci: tuple[float, float],
    met: bool,
    target_rate: float,
) -> str:
    if runs == 0:
        return (
            f"- {name}: {passes}/{runs} — "
            f"target >={target_rate:.0%}: not evaluated"
        )
    rate = passes / runs
    return (
        f"- {name}: {passes}/{runs} = {rate:.1%} "
        f"(95% CI {ci[0]:.3f}–{ci[1]:.3f}) — "
        f"target >={target_rate:.0%}: {_met(met)}"
    )


def _median_text(value: float, evaluated: bool) -> str:
    return f"{value:.0f}" if evaluated else "-"


def _met(flag: bool) -> str:
    return "met" if flag else "NOT met"


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def _joined(values: object) -> str:
    return ", ".join(str(value) for value in cast("list[object]", values))


def _false_text(value: object) -> str:
    return "not evaluated" if value is None else str(value)


def _arm_medians(records: Sequence[RunRecord]) -> dict[str, float]:
    tokens = _numbers([r.input_tokens for r in records])
    requests = _numbers([r.requests for r in records])
    walls = [float(r.wall_seconds) for r in records]
    durations = [float(ms) for r in records for ms in r.final_check_ms]
    return {
        "input_tokens": _median(tokens),
        "requests": _median(requests),
        "wall_seconds": _median(walls),
        "final_check_ms": _median(durations),
    }


def _arm_final_check(records: Sequence[RunRecord]) -> dict[str, object]:
    with_log = [r for r in records if r.final_checks is not None]
    false_values = [
        r.false_rejections for r in records if r.false_rejections is not None
    ]
    return {
        "rejections": sum(r.final_rejections for r in records),
        "runs_with_rejection": sum(
            1 for r in records if r.final_rejections >= 1
        ),
        "recovered": sum(
            1
            for r in with_log
            if r.final_rejections >= 1 and r.outcome == "pass"
        ),
        "false_rejections": sum(false_values) if false_values else None,
        "false_rejection_unknown": sum(
            r.false_rejection_unknown for r in records
        ),
    }


def _arm_final_line(name: str, stats: dict[str, object]) -> str:
    return (
        f"- Final check {name}: rejections {stats['rejections']} "
        f"in {stats['runs_with_rejection']} runs | "
        f"recovered {stats['recovered']} | "
        f"false rejections {_false_text(stats['false_rejections'])}"
        f"{_unknown_text(stats['false_rejection_unknown'])}"
    )


def _unknown_text(count: object) -> str:
    return f" ({count} unknown)" if count else ""


def _pair_cell(record: RunRecord) -> dict[str, object]:
    return {
        "outcome": record.outcome,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "requests": record.requests,
        "wall_seconds": record.wall_seconds,
    }


def _pair_row(pair: dict[str, object]) -> str:
    cell_a = cast("dict[str, object]", pair["a"])
    cell_b = cast("dict[str, object]", pair["b"])
    return (
        f"| {pair['seed']} | {pair['task_id']} | "
        f"{_cell(cell_a)} | {_cell(cell_b)} |"
    )


def _cell(side: dict[str, object]) -> str:
    wall = cast("float", side["wall_seconds"])
    return (
        f"{side['outcome']} {_optional(side['input_tokens'])}/"
        f"{_optional(side['output_tokens'])}/"
        f"{_optional(side['requests'])}/{wall:.1f}"
    )


def _optional(value: object) -> str:
    return "-" if value is None else str(value)
