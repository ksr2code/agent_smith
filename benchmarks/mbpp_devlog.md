# MBPP bench devlog

Append-only: `python -m benchmarks.mbpp_bench run` adds one row per task
run; a row is never edited, dropped or re-run under the same label. Each
row is backed by the artifact directory named in its last column (under
the bench cache, not committed). `fc` = final checks/rejections/
infrastructure failures (`-` when the run kept no final-check log);
`recovered` = a rejected answer was followed by an accepted one;
`false_rej` = rejected answers the grader would have accepted;
`grader` = the moulinette's `Overall` line (PASSED/FAILED; ERROR = it
crashed, NONE = not run).

| run_id | started_utc | label | split | seed | task | model | check | commit | outcome | detail | grader | claimed | iters | requests | retries | in | out | agent_s | wall_s | fc | recovered | false_rej | artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smoke/train-9/gemini-3.5-flash-lite/744 | 2026-12-24T01:17:51Z | smoke | train | 9 | 744 | gemini-3.5-flash-lite | sandbox | e5640ff | pass |  | PASSED | yes | 2 | 2 | 0 | 1420 | 146 | 10.6 | 12.1 | 1/0/0 | no | 0 | smoke/train-9/runs/gemini-3.5-flash-lite/744 |
| smoke/train-9/gemini-3.5-flash-lite/764 | 2026-12-24T01:18:12Z | smoke | train | 9 | 764 | gemini-3.5-flash-lite | sandbox | e5640ff | pass |  | PASSED | yes | 2 | 2 | 0 | 1395 | 137 | 6.2 | 7.8 | 1/0/0 | no | 0 | smoke/train-9/runs/gemini-3.5-flash-lite/764 |
