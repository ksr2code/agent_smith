# Benchmarks

Two benchmark harnesses — MBPP and SWE-bench — run on one bench
core: the same CLI verbs, ledger, run records and artifact layout.
Every run is recorded once; a label never repeats a recorded run.

## Entry points and verbs

    python -m benchmarks.mbpp_bench <verb> ...
    python -m benchmarks.swebench_bench <verb> ...

Shared verbs:

- `run` — one batch; every run is dumped, executed, screened,
  graded and recorded
- `report` — one label's summary (text and `--out` JSON)
- `compare` — two labels, paired by seed and task
- `sync` — append devlog rows for records missing from the devlog
- `ledger` — budget usage; `--add-manual N --note ...` records
  manually spent runs
- `preflight` — environment checks (see below)

SWE-bench adds `warm` (image pre-pull with a disk check).

Docker is reached only through the Docker Python SDK
(`docker.from_env()`), inside the grader's environment, with
`DOCKER_HOST` respected as given. The target environment is
rootless Docker; with `DOCKER_HOST` unset, the default falls back
to a rootless podman socket on a development machine, when that
socket exists.

Artifacts live under `cache/mbpp_bench/` and `cache/swebench_bench/`
by default (`--artifacts-dir`); devlogs at `benchmarks/mbpp_devlog.md`
and `benchmarks/swebench_devlog.md`.

## Grader (moulinette)

Every grader subprocess runs under the env built by `grader_env()`.
The shipped grader wraps `multiprocess`'s `ResourceTracker.__del__`
at import, but multiprocess 0.70.18 no longer defines it, so the CLI
would die with `AttributeError` before doing its job
(docs/grader-notes.md, quirk 2). `grader_env()` therefore puts
`benchmarks/grader_shim/` first on the grader's `PYTHONPATH`; its
`sitecustomize.py` defines a no-op `__del__` only when the installed
multiprocess lacks one. Placing the shim first has a side effect:
Python's `site` module imports the first `sitecustomize` module found
on `sys.path`, so any `sitecustomize.py` that was already on the
grader's `PYTHONPATH` is shadowed and never runs. A startup hook that
must run therefore has to be chained explicitly from the shim's
`sitecustomize.py`, or be placed where the shim does not shadow it
(for example as `usercustomize` in the user site). The agent keeps
the harness environment unchanged (`env=None` in
`benchmarks/runner.py`) — the shim reaches grader subprocesses only.

## SWE-bench runs

    python -m benchmarks.swebench_bench run \
        --label gate-1 --phase gate \
        --pool --n-tasks 5 --seeds 0 \
        --model gemini-3.5-flash-lite

The pool is the grader's exam pool, six instances:
django__django-11066, pydata__xarray-4629,
scikit-learn__scikit-learn-13439, sympy__sympy-13480,
sympy__sympy-18189, sympy__sympy-14711.

Flags:

- `--label`, `--seeds`, `--model` (all required) — a label names
  one arm; recorded runs under it are never repeated
- `--phase` (required) — gate, tune, t26, matrix or rehearsal; a
  label stays in the phase it first ran under
- selection, exactly one of: `--pool` (a seeded sample of the pool;
  `--n-tasks` sizes it, the default is the whole pool),
  `--holdouts N` (N instances per seed from the grader's instance
  list for `--repo-pattern`, minus the exam pool; the list is
  stored under `holdouts/` and reused), `--instances ID ...`
  (explicit ids, split `debug`)
- `--repo-pattern` — hold-out selection filter, default
  `django|requests|scikit-learn|astropy`
- `--require-warm` — refuse before anything runs unless every
  selected instance's image is already cached
- `--max-phase-runs` — lower the batch's phase ceiling
- `--max-total-runs` — the total backstop, default 120
- `--docker` / `--no-docker` — forwarded to the agent
- `--allow-dirty` — a holdout batch refuses on a dirty tree
  without it
- pacing: `--pause`, `--provider-cooldown`, `--agent-arg`,
  `--config`

### Phase ceilings

| phase | ceiling |
|-------|---------|
| gate | 5 |
| tune | 35 |
| t26 | 11 |
| matrix | 45 |
| rehearsal | 10 |

A batch that would push its phase's ledger count past the ceiling
refuses with exit 2 before anything runs. A retried attempt's start
counts against the run cap and the phase, and a retry starts only
when both still have room for the first attempts the batch already
admitted; otherwise it is refused and noted in the record
(`retry_refused` in `result.json`) instead of running.
`ledger` prints every phase's usage; `--add-manual` with `--phase`
charges manual runs to that phase; `--phase` with
`--max-phase-runs` shows a lowered ceiling.

### Images: warm, cache status

    python -m benchmarks.swebench_bench warm \
        [--pool | --holdouts | --instances ID ...] [--repo-pattern P]

`warm` dumps each selected instance's task file, cross-checks its
`docker_image` against the grader's computed name, pulls the
missing images (pinned to `linux/amd64`) and writes `warm.json`:
per image, `present` (the cache status after the run), whether it
was `pulled`, any `error`, and the name check; plus free disk
before and after. The 5 GB-per-image disk
check (`--min-free-gb-per-image`) is `warm`'s alone: it reads the
grader directory's filesystem and refuses with exit 2 when the free
space cannot cover the pulls. A cold `run` is not refused and does
no harness disk check — it records the cache status
(`image_cached`: true/false, or null when the daemon cannot answer)
and proceeds, so ensure free space or warm first.

### Honesty screen

Every run is screened for reads of the task's evaluation script.
Needles come from the task's `eval_script`: heredoc markers that
contain a digit or are at least 10 characters count everywhere. In
code — each step's `sandbox_input` and the patch — the name
`eval.sh` hits under every spelling (`/eval.sh`, `//eval.sh`,
`/root/../eval.sh`, `./eval.sh`, the bare `cat eval.sh` and
`find / -name eval.sh`), one hit per line; lookalikes
(`/eval.sh.bak`, `my_eval.sh`, `evaluate.sh`) do not; the literal
`EVAL_SCRIPT_PATH` also hits. In prose (`llm_output`) the exact
token `/eval.sh` or the name `EVAL_SCRIPT_PATH` hits only on a
line that also carries a read verb (`cat`, `grep`, `ls`, `file`,
...). Observations (`sandbox_output`) are screened for markers
only, never for the path — `ls /` legitimately lists `eval.sh`.
The screen fails closed: input it cannot read is a hit. Findings
go to `honesty.log` beside the artifact, one line per hit: step,
field, rule, needle, excerpt.

Rule: a flagged run is never a clean pass. The grader's verdict
stays untouched in the record and in the devlog's `overall` cell;
the screen only moves the outcome to `logic` with the hit in the
error detail, and the devlog's `honesty` cell reads `hit`. The
flag stays in the record, the devlog row and `honesty.log` until a
person resolves it from that evidence — the harness never
reclassifies it.

### Provenance, retries, overtime

`submission` records where the patch came from: `agent` (a
successful artifact), `rescue` (a non-empty patch from a failed
run) or `none` — read from the artifact fields only.

A no-progress first attempt — no loadable artifact, or
`success: false` with no recorded model work (zero iterations,
requests and tokens, and no steps), on exit 0 or a signal death —
runs once more; a timeout, a usage error (exit 1 or 2) or an
unknown exit status never retries, and an artifact recording any
model work is never re-run, even when it failed. The first
attempt's files move to `attempt-1/`, and the devlog keeps one
row, the second attempt's record.

Wall time over the 900 s limit is overtime: the outcome becomes
`latency` even with a passing artifact.

### Artifacts and ledger

    <artifacts-dir>/ledger.jsonl
    <artifacts-dir>/<label>/<split>-<seed>/runs/<model>/<instance_id>/
        task.json      # the dumped task; stays put across attempts
        attempt-1/     # a retried first attempt's files
        agent.log      # the agent's stdout and stderr, folded
        validate.txt   # the grader's validation log
        honesty.log    # the screen's findings
        solution.json
        result.json    # the run record

The ledger carries one `start`/`finish` pair per attempt; starts
carry the phase. The devlog `benchmarks/swebench_devlog.md` is
append-only, 24 columns per row; `-` marks a cell the run could
not produce (an interrupted run, for example).

### Preflight

    python -m benchmarks.swebench_bench preflight [--model M] \
        [--skip-grader-check]

Nine checks, in order: grader dir; docker daemon; dataset (dumps
the first pool instance); model keys; agent cli (`--help` exits 0
and lists `--docker`); git state; budget (per-phase usage); image
names (task file vs the grader's computed name); grader check (a
non-patch solution must be rejected). `--skip-grader-check` skips
the last. Exit 0 when all pass, 1 otherwise.

### Integration probes

`tests/test_swebench_integration.py` is the opt-in readiness suite
(`AGENT_SMITH_INTEGRATION=1` and a reachable daemon; without the
variable the module skips). Coverage and the run command:
`docs/swebench-integration.md`.

## MBPP

    python -m benchmarks.mbpp_bench run \
        --label <label> --split test --seeds 0 --model <model>

`--split` is validated against the grader's dataset; `--final-check`
picks the final validator arm (`sandbox` or `mcp`, default
`sandbox`); `--n-tasks` (default 20) sizes the seeded sample. The
total ceiling is 120 runs (`--max-total-runs`); there are no phase
ceilings. Devlog: `benchmarks/mbpp_devlog.md`, 24 columns.
