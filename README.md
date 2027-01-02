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

### Docker lifecycle tests (T22)

Run `uv run pytest -q tests/test_docker_env.py` for the default tests.
They simulate Docker to check CLI arguments, ownership, cleanup retries,
signal time limits and the age threshold for removing old containers.

The Docker CLI uses your Docker context or `DOCKER_HOST`. For a direct
run with rootless Docker, select the rootless context or export the
user socket in the same shell if you use the default Linux context:

```bash
export DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/docker.sock"
docker info
```

The harness detects the user socket for the grader when
`DOCKER_HOST` is unset. Direct runs do not inherit that setting.

For real containers, start Docker and cache the test image first:

```bash
docker pull --platform=linux/amd64 debian:bookworm-slim
T22_DOCKER_TESTS=1 uv run pytest -v tests/test_docker_env.py
```

This also checks the local image cache, startup, command execution, file
copying, removal, normal exit, SIGTERM cleanup, SIGKILL self-removal and
an isolated sweep. The tests use Debian and do not require a SWE-bench task.

`uv run python -m docker_env sweep` removes containers labeled
`agent-smith=1` older than 30 minutes. **`make clean-containers` removes
all containers with that label, including active tasks.**
If Docker cannot list containers, manual cleanup exits with an error.
The startup sweep logs a warning and lets the task continue.

### SWE-bench tools in Docker (T23)

Run `uv run pytest -q tests/test_swebench_docker.py` for local reads and
mocked checks of paths, command arguments, bulk scans and Git base commits.
For real containers, start Docker and cache the test image with Git and Python:

```bash
docker pull --platform=linux/amd64 python:3.10-bookworm
T23_DOCKER_TESTS=1 uv run pytest -q tests/test_swebench_docker.py
```

The real tests compare all nine tools on the host and in temporary
containers. Search results use each project's absolute path prefix.
The suite also checks missing files, timeouts, scan limits and patch
generation in empty repositories. Docker searches and file listings allow
30 seconds and 64 MiB of JSON output per scan. An incomplete scan raises
an error so callers never receive partial results.

Set `AGENT_CONTAINER` to the running container ID and `TESTBED_PATH` to
its project directory (usually `/testbed`). Set `EVAL_SCRIPT_PATH` to the
script inside that container (usually `/eval.sh`). The image needs Python 3,
Git, Bash and GNU coreutils. Unset `AGENT_CONTAINER` to use local tools.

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

## Worker tests (T06 and T07)

- `make sandbox-tests` runs `tests/test_worker_security.py` through the
  parent process. Use `make sandbox-tests-linux` for Linux memory checks.
- `T07_MBPP_TESTS=1 uv run pytest -q tests/test_worker_compatibility.py`
  checks Python sequence methods and 20 local training and fewshot solutions.
  Set `MOULINETTE_DIR` as described above. Without the opt-in flag only the
  sequence example runs in this file.

See [Worker verification](docs/worker-verification.md) for the full test
list, Linux commands and results on both platforms.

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

## System architecture

### SWE-bench in Docker: who starts each process?

Each box is a process on the host. Arrows point from parent to child.
**① starts ② and ③. Only ③ starts ④ for this file write.**

```mermaid
flowchart TD
    A["① Agent main process<br/>Main thread runs the agent loop<br/>Reader thread receives messages from ②<br/>MCP client thread talks to ③"]
    B["② Sandbox Worker<br/>Runs the model's Python code"]
    C["③ MCP tool server<br/>Reader 1 reads stdout from ④<br/>Reader 2 reads stderr from ④<br/>Writer sends file contents to ④ via stdin"]
    D["④ Docker CLI<br/>Runs docker exec for this write"]
    A -->|starts| B
    A -->|starts| C
    C -->|starts via Popen| D
    classDef agent fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef worker fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef server fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef cli fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    class A agent
    class B worker
    class C server
    class D cli
```

**Write request** — ② asks ① to call a tool. ① sends the request to ③ over MCP.
③ starts ④ to run a Python script in the existing container.

**Result** — ③ reads the output from ④ and replies to ①. The tool call
returns in ②, and the model's Python code continues.

| Process | Direct parent | Code |
| --- | --- | --- |
| ① Agent | Entry point | [Worker reader](sandbox/process.py#L192) · [MCP client thread](mcp_client/manager.py#L52) |
| ② Sandbox Worker | ① Agent | [Start Worker](sandbox/process.py#L179) · [Send tool request](sandbox/worker_protocol.py#L132) |
| ③ MCP tool server | ① Agent | [Start server](mcp_client/manager.py#L370) · [Prepare write](mcp_tools_swebench.py#L756) · [Two readers](mcp_tools_swebench.py#L403) · [Writer](mcp_tools_swebench.py#L428) |
| ④ Docker CLI | ③ MCP tool server | [Start CLI with Popen](mcp_tools_swebench.py#L386) |
