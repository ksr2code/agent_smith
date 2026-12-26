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
| T06 | Security battery, written first (red) | B | in-progress | [PR #7](https://github.com/ksr2code/agent_smith/pull/7) in review on `feat/sys-security-battery`. `make sandbox-tests-linux` collected 160 tests, all blocked at setup by missing `sandbox.config`. Parent-package case pending T07 import gate review. Keep off main until green. |
| T07 | Worker core + attribute policy | B | in-progress | Review on `feat/sys-worker-core`. Run `make sandbox-tests TESTS=tests/test_worker_execution.py` and the Linux equivalent. Full battery awaits T08. Reference-solution regression pending. |
| T08 | SandboxProcess (parent side) | B | in-progress | Review on `feat/sys-sandbox-process` against `feat/sys-worker-core`. Run `make sandbox-tests TESTS=tests/test_sandbox_process.py` and `make sandbox-tests-linux`. |
| T09 | Sandbox REPL CLI | B | in-progress | Review on `feat/sys-sandbox-cli` against `feat/sys-sandbox-process`. Run `make sandbox-tests TESTS=tests/test_sandbox_cli.py`. MCP connections follow in T12. |
| T10 | SWE-bench tools, local mode | A (ADR-0013 clause 2) | done | merged to main (PR #6, merge 53e3ae5); 305 tests, ruff/format/mypy/flake8 clean; ADR-0009 Accepted |
| T11 | MBPP run_tests tool | A (ADR-0013 clause 2) | done | merged to main (PR #8, merge 7068c93); 331 tests on the branch, ruff/format/mypy/flake8 clean |
| T12 | MCP client manager + stubs + dispatcher | A | in-progress | manager + stubs (PR #15); dispatcher with the uncapped dispatch path (PR #16); REPL `--mcp-stdio` / `--mcp-server` wired in `sandbox/cli.py`: stdio and HTTP round trips through the Worker, a failed call keeps the session usable, a failed connect keeps the REPL running, every exit closes the server; PR pending |
| T13 | Tool result formatting | A | done | merged to main (PR #9, merge 6473af5); 322 tests on the branch, ruff/format/mypy/flake8 clean |
| T14 | Dynamic sandbox manual | A | done | merged to main (PR #13, merge b1f8f4d); ruff/format/mypy/flake8 clean |
| T15 | LLM client, keys, usage | A | done | merged to main (PR #4, merge 1b70613); 72 tests, ruff/mypy clean; ADR-0006 Accepted; particle-1 slot open (shared-pool 429, follow-up) |
| T16 | Code extractor | A | done | merged to main (PR #5, merge 74776df); 132 tests, ruff/format/mypy/flake8 clean; ADR-0004 Accepted; the same PR carried the T15 client follow-ups and the atomic solution.json write |
| T17 | System prompts | A | done | merged to main (PR #13, merge b1f8f4d); ruff/format/mypy/flake8 clean |
| T18 | Agent loop + budget | A | done | merged to main (PR #14, merge bce8f61); ruff/format/mypy/flake8 clean |
| T19 | MBPP CLI | A | in-progress | CLI + fresh-sandbox final validator on feat/agt-mbpp-cli (agent_mbpp.py, agent/final_check.py, agent/task_prompt.py); first real run PASSED with limits off (gemini-3.5-flash-lite, mbpp_11: 2 iterations, 2 requests, 1453 input / 205 output tokens, 12.7 s); limits-on run: PASSED (2 iterations, 2 requests, 1425 input / 177 output tokens, 11.4 s); PR pending |
| T20 | MBPP harness + tuning ≥80% | A | in-progress | harness, devlog and metrics on feat/agt-mbpp-bench (PR #18, pending review); official test-split measurement at commit 50dd17e — official-sandbox 37/40 pass, official-mcp 38/40 pass, 40 paired runs, both targets met (pass rate >= 80%, wall p95 <= 100 s); 113/120 task runs used; critical path |
| T21 | SWE-bench layout ADR-0003 | A | done | ADR-0003 Accepted — accepted by both members 2026-12-25 (review on PR #23); PR pending |
| T22 | Docker lifecycle + cleanup | B | todo | may be pulled forward after T02 study |
| T23 | SWE-bench tools, Docker mode | B | todo | — |
| T24 | SWE-bench CLI + hard gate | A | todo | critical path |
| T25 | SWE-bench harness + tuning ≥4/6 | A+B | in-progress | harness on feat/agt-swebench-bench (stage A: PR #26); tuning ≥4/6 and the official runs pending. critical path |
| T26 | Red-team pass + allowlist audit | B+A | todo | never cut |
| T27 | Unknown-server compatibility | A | todo | — |
| T28 | Quality pass + Linux + FREEZE | A | todo | critical path |
| T29 | Benchmark matrix + ablation | A+S | todo | critical path |
| T30 | BENCHMARK_REPORT.md | S | todo | — |
| T31 | README.md | S | todo | — |
| T32 | Final checks + defense rehearsal | A | todo | never cut |
