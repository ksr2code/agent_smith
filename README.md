*This project has been created as part of the 42 curriculum by ksmailov, wehan.*

# Agent Smith

An autonomous coding agent: an LLM writes Python, a restricted sandbox
executes it, tools reach the repository through MCP, and a
Thought → Code → Observation loop repeats until `final_answer()` —
solving MBPP tasks and real SWE-bench bugs within strict resource
limits.

**Status:** work in progress — see the plan documents below.

## Documentation

- `docs/planning/PROJECT_PLAN.md` — vision, decisions (ADR program), milestones, risks
- `docs/planning/IMPLEMENTATION_PLAN.md` — task-by-task specification and acceptance gates
- `docs/planning/TEAM_WORKFLOW.md` — how we work: ownership, reviews, routine

## Setup

```bash
uv sync          # Python 3.10 project environment
make test        # unit tests (no network, no LLM calls)
```

### Grader (moulinette)

The grader lives NEXT TO this repository — the exam's own layout
(`--moulinette-path`); inside the repository the enclosing `.gitignore`
makes its build produce an empty wheel. Put it at `../moulinette`, or
point `MOULINETTE_DIR` (or `--moulinette-dir`) at it:

```bash
git clone <moulinette-url> ../moulinette && (cd ../moulinette && uv sync)
```

`validate` needs a Docker-compatible daemon. Export `DOCKER_HOST`
yourself for anything else; when it is unset, the bench harness uses
`$XDG_RUNTIME_DIR/docker.sock` (rootless Docker) or
`$XDG_RUNTIME_DIR/podman/podman.sock` (rootless podman), whichever
exists first — enable one with e.g. `systemctl --user enable --now
docker` or `podman.socket`.

## Benchmarks (MBPP)

```bash
make bench-mbpp ARGS="preflight --model gemini-3.5-flash-lite"
make bench-mbpp ARGS="run --label try1 --split train --seeds 1 --n-tasks 5 --model gemini-3.5-flash-lite"
make bench-mbpp ARGS="report --label try1"
make bench-mbpp ARGS="compare --a try1 --b try2"
```

Each task run is dump → `python -m agent_mbpp` (own process group, kill
timeout) → `moulinette_eval validate` → one JSON record under
`cache/mbpp_bench/<label>/<split>-<seed>/runs/<model>/<task>/` and one
append-only row in `benchmarks/mbpp_devlog.md`. A run passes only on the
grader's literal `Overall: PASSED`. Outcomes: `pass`, `logic` (claimed
success the grader rejects within limits), `budget`, `latency`, `crash`,
`provider`, `infra`. Runs are never re-run or overwritten under the same
label; the ledger under the artifacts directory enforces a ceiling of
task runs (`--max-total-runs`, default 120). One batch, or one manual
`ledger` update, runs at a time per artifacts directory; a second is
refused while `.batch.lock` is held. Tune on the `train` split;
`test` requires a clean tree (`--allow-dirty` overrides).
