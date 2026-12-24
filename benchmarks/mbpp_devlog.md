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
| train-r1/train-1/gemini-3.5-flash-lite/611 | 2026-12-24T01:22:06Z | train-r1 | train | 1 | 611 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1558 | 194 | 10.9 | 12.5 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/611 |
| train-r1/train-1/gemini-3.5-flash-lite/619 | 2026-12-24T01:22:28Z | train-r1 | train | 1 | 619 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1542 | 214 | 6.0 | 7.5 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/619 |
| train-r1/train-1/gemini-3.5-flash-lite/622 | 2026-12-24T01:22:45Z | train-r1 | train | 1 | 622 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1654 | 269 | 8.8 | 10.4 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/622 |
| train-r1/train-1/gemini-3.5-flash-lite/631 | 2026-12-24T01:23:04Z | train-r1 | train | 1 | 631 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1404 | 150 | 12.6 | 14.1 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/631 |
| train-r1/train-1/gemini-3.5-flash-lite/639 | 2026-12-24T01:23:28Z | train-r1 | train | 1 | 639 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1454 | 166 | 12.5 | 14.1 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/639 |
| train-r1/train-1/gemini-3.5-flash-lite/733 | 2026-12-24T01:23:51Z | train-r1 | train | 1 | 733 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1705 | 343 | 6.8 | 8.3 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/733 |
| train-r1/train-1/gemini-3.5-flash-lite/742 | 2026-12-24T01:24:08Z | train-r1 | train | 1 | 742 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1455 | 175 | 6.2 | 7.7 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/742 |
| train-r1/train-1/gemini-3.5-flash-lite/745 | 2026-12-24T01:24:25Z | train-r1 | train | 1 | 745 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1619 | 270 | 6.2 | 7.7 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/745 |
| train-r1/train-1/gemini-3.5-flash-lite/748 | 2026-12-24T01:24:42Z | train-r1 | train | 1 | 748 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1454 | 174 | 7.2 | 8.7 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/748 |
| train-r1/train-1/gemini-3.5-flash-lite/757 | 2026-12-24T01:25:00Z | train-r1 | train | 1 | 757 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1476 | 190 | 5.8 | 7.3 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/757 |
| train-r1/train-1/gemini-3.5-flash-lite/770 | 2026-12-24T01:25:16Z | train-r1 | train | 1 | 770 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1400 | 149 | 6.0 | 7.5 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/770 |
| train-r1/train-1/gemini-3.5-flash-lite/785 | 2026-12-24T01:25:33Z | train-r1 | train | 1 | 785 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 5 | 6 | 1 | 4612 | 449 | 26.7 | 28.2 | 2/1/0 | yes | 1 | train-r1/train-1/runs/gemini-3.5-flash-lite/785 |
| train-r1/train-1/gemini-3.5-flash-lite/788 | 2026-12-24T01:26:12Z | train-r1 | train | 1 | 788 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1438 | 156 | 6.1 | 7.6 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/788 |
| train-r1/train-1/gemini-3.5-flash-lite/791 | 2026-12-24T01:26:29Z | train-r1 | train | 1 | 791 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1656 | 239 | 5.9 | 7.4 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/791 |
| train-r1/train-1/gemini-3.5-flash-lite/798 | 2026-12-24T01:26:45Z | train-r1 | train | 1 | 798 | gemini-3.5-flash-lite | sandbox | e9c7fa3 | pass |  | PASSED | yes | 2 | 2 | 0 | 1376 | 126 | 10.0 | 11.5 | 1/0/0 | no | 0 | train-r1/train-1/runs/gemini-3.5-flash-lite/798 |
