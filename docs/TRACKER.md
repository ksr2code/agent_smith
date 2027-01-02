# Task tracker

Source of truth for task and gate status. GitHub Issues are not used;
if a remote/PR workflow starts later, gates may be mirrored to a
GitHub milestone board — until then this file is authoritative.

Update rules: the row is updated in the same commit (or the merge
commit) that changes the task's state. Statuses: todo | in-progress |
blocked | waiting | done. Evidence points at commits and commands,
never at summaries. Owners: A, B, S (shared) per the implementation
plan. This file records state only — how work is produced is not
tracked here.

## Gates

| Gate | Target | Status | Open items |
|---|---|---|---|
| M0 | 2026-11-13 | waiting | docs/protocol.md review by BOTH members; then one retro line in docs/log.md |
| M1 | 2026-11-20 | todo | — |
| M2 | 2026-11-27 | todo | — |
| M3 | 2026-12-04 | todo | — |
| M4 | 2026-12-16 | todo | — |
| M5 | 2026-12-29 | todo | — |

(Target dates and cut-line live in docs/planning/IMPLEMENTATION_PLAN.md
under "Milestones and gates" — that section stays authoritative.)

## Tasks

| ID | Task | Owner | Status | Evidence / notes |
|---|---|---|---|---|
| T01 | Repo, tooling, skeleton | S | done | merged to main (95d0dfb..e30f2db); pytest 5/5, lint/types clean; ADR-0010; docker Linux path proven |
| T02 | Study the example moulinette + runbook | A | done | merged (5430572..5103f0b); docs/grader-notes.md; models.py byte-provenance test; pydantic 2.12.5 correction |
| T03 | Models + solution IO | A | done | merged (9550a84); totals formula source-verified vs example grader |
| T04 | Worker protocol spec + ADR-0001/0002 | A | done | merged (e9d1646, c95ea5c); docs/protocol.md v1 — both-member review pending (see M0) |
| T05 | MCP SDK pin on 3.10 | A | done | merged (ac4e610, 8a9d9c7); mcp 1.30.0, both transports as committed tests |
| T06 | Security battery, written first (red) | B | in-progress | merged to main (PR #7, merge 4acb90a); [parent and Worker checks](worker-verification.md) recorded on macOS and Linux. Review the early denials and remaining coverage limits before closing. |
| T07 | Worker core + attribute policy | B | in-progress | merged to main (PR #10, merge a830bf6); [20 reference solutions and sequence methods](worker-verification.md) passed on macOS and Linux. ADR-0005 still needs the architect’s decision. |
| T08 | SandboxProcess (parent side) | B | done | merged to main (PR #11, merge 9eec0ea; fixes PR #19 a84eb4a, PR #24 f29ded3); at PR #11 `make test` on macOS 630 passed and `make sandbox-tests-linux TESTS='tests'` 635 passed |
| T09 | Sandbox REPL CLI | B | done | merged to main (PR #12, merge 7f2939e); at PR #12 `make sandbox-tests-linux TESTS='tests'` 666 passed, no skips, and `pgrep -f sandbox.worker` is empty after the REPL exits; MCP options wired by PR #20 |
| T10 | SWE-bench tools, local mode | A (ADR-0013 clause 2) | done | merged to main (PR #6, merge 53e3ae5); 305 tests, ruff/format/mypy/flake8 clean; ADR-0009 Accepted |
| T11 | MBPP run_tests tool | A (ADR-0013 clause 2) | done | merged to main (PR #8, merge 7068c93); 331 tests on the branch, ruff/format/mypy/flake8 clean |
| T12 | MCP client manager + stubs + dispatcher | A | done | merged to main (PR #15 merge 0945b1a, PR #16 merge 0d08840, PR #20 merge 2d59830): manager + stubs, dispatcher, REPL `--mcp-stdio` / `--mcp-server` |
| T13 | Tool result formatting | A | done | merged to main (PR #9, merge 6473af5); 322 tests on the branch, ruff/format/mypy/flake8 clean |
| T14 | Dynamic sandbox manual | A | done | merged to main (PR #13, merge b1f8f4d); ruff/format/mypy/flake8 clean |
| T15 | LLM client, keys, usage | A | done | merged to main (PR #4, merge 1b70613); 72 tests, ruff/mypy clean; ADR-0006 Accepted; particle-1 slot open (shared-pool 429, follow-up) |
| T16 | Code extractor | A | done | merged to main (PR #5, merge 74776df); 132 tests, ruff/format/mypy/flake8 clean; ADR-0004 Accepted; the same PR carried the T15 client follow-ups and the atomic solution.json write |
| T17 | System prompts | A | done | merged to main (PR #13, merge b1f8f4d); ruff/format/mypy/flake8 clean |
| T18 | Agent loop + budget | A | done | merged to main (PR #14, merge bce8f61); ruff/format/mypy/flake8 clean |
| T19 | MBPP CLI | A | done | merged to main (PR #17, merge cca55cf); real run dump → run → `moulinette_eval validate mbpp` → PASSED with limits off and on (docs/log.md, 2026-12-23) |
| T20 | MBPP harness + tuning ≥80% | A | done | merged to main (PR #18, merge 9cb11b5); official test-split measurement at commit 50dd17e, seeds 101 and 102: official-sandbox 37/40 (92.5%), official-mcp 38/40 (95.0%), wall p95 19.3 s / 25.8 s, both targets met (pass rate ≥ 80%, p95 ≤ 100 s); records in benchmarks/metrics and the devlog; 113/120 task runs used |
| T21 | SWE-bench layout ADR-0003 | A | done | merged to main (PR #23, merge 691dbbd); ADR-0003 Accepted by both members, 2026-12-25 |
| T22 | Docker lifecycle + cleanup | B | in-progress | review on `feat/sys-docker-lifecycle` (ADR-0008 proposed) |
| T23 | SWE-bench tools, Docker mode | B | in-progress | review on `feat/sys-swebench-docker` (based on T22) |
| T24 | SWE-bench CLI + hard gate | A | in-progress | critical path — hard gate PASSED 2026-12-28 in local mode: `django__django-11066`, `gemini-3.5-flash-lite`, 9 of 30 iterations, 29,445 input / 302 output tokens, 61.6 s (`moulinette_eval validate swebench` → PASSED; docs/log.md 2026-12-28, benchmarks/swebench_devlog.md); hard gate PASSED 2027-01-02 in Docker mode on `8cdf8d6` (this branch with `main` merged): `django__django-11066`, `gemini-3.5-flash-lite`, 11 of 30 iterations, 37,209 input / 415 output tokens, 55.5 s (`moulinette_eval validate swebench` → PASSED; docs/log.md 2027-01-02, benchmarks/swebench_devlog.md); open: the elapsed-time item D3 |
| T25 | SWE-bench harness + tuning ≥4/6 | A+B | in-progress | harness on feat/agt-swebench-bench (stage A: PR #26); tuning started 2026-12-28: four of five pool instances attempted pass in local mode with `gemini-3.5-flash-lite` and reproduce; `sympy-14711` open (bare definitions instead of `edit_file`); model probes started (benchmarks/swebench_devlog.md); tuning done in Docker mode 2027-01-02 on `main` (`7e83fa4`): pool 6/6 (seed 0) and 5/6 (seed 1), four hold-outs recorded (two pass), hand metrics on three traces; `sympy-14711` passes once in two draws (bare code instead of `edit_file` on the failing draw); follow-up levers documented in docs/log.md (prompt unchanged = final); official runs pending |
| T26 | Red-team pass + allowlist audit | B+A | todo | never cut |
| T27 | Unknown-server compatibility | A | done | merged to main (PR #22, merge a08a4ff); tests in `tests/test_unknown_server.py` on both transports; no product-code change |
| T28 | Quality pass + Linux + FREEZE | A | todo | critical path; planned, each with the check that closes it: (1) one bounded help probe — the two `agent_cli_help` copies (`benchmarks/mbpp.py`; `benchmarks/swebench.py` from PR #27) become one helper with a subprocess timeout, and a stalled `--help` fails that preflight check inside the bound while the other checks complete; (2) reassess `benchmarks/swebench.py` from PR #27 (about 700 lines) for cohesion and maintainability — split only if technically justified |
| T29 | Benchmark matrix + ablation | A+S | todo | critical path |
| T30 | BENCHMARK_REPORT.md | S | todo | — |
| T31 | README.md | S | todo | — |
| T32 | Final checks + defense rehearsal | A | todo | never cut |
