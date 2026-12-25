# MBPP bench devlog

Append-only: `python -m benchmarks.mbpp_bench run` adds one row per task
run; a row is never edited, dropped or re-run under the same label. Each
row is backed by the artifact directory named in its last column (under
the bench cache, not committed). `fc` = final checks/rejections/
infrastructure failures (`-` when the run kept no final-check log);
`recovered` = a rejected answer was followed by an accepted one;
`false_rej` = rejected answers the grader would have accepted (`(N
unknown)` = rechecks the grader could not decide);
`grader` = the moulinette's `Overall` line (PASSED/FAILED; ERROR = it
crashed, NONE = not run).

| run_id | started_utc | label | split | seed | task | model | check | commit | outcome | detail | grader | claimed | iters | requests | retries | in | out | agent_s | wall_s | fc | recovered | false_rej | artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L/train-1/m/11 | 2026-01-01T00:00:00Z | L | train | 1 | 11 | m | sandbox | abc1234 | pass |  | PASSED | yes | 3 | 4 | 1 | 120 | 40 | 9.0 | 11.5 | 3/1/0 | yes | 0 | L/train-1/runs/m/11 |
