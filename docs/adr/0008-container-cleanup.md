# ADR-0008 — SWE-bench container lifetime

- Status: Proposed
- Date: 2026-12-23
- Owners: Systems and Architect

## Context

The grader can send SIGTERM and then SIGKILL to the agent and its
children. Docker manages containers separately. A Python finally block
cannot run after SIGKILL. A sweep alone would depend on another run.

## Options considered

- Docker CLI or Python SDK. The CLI works with the standard library's
  `subprocess` and passes arguments verbatim without a shell. The SDK
  would add a dependency.
- Container timer or host watchdog. The timer survives SIGKILL of the
  agent and its children. No separate watchdog has to stay alive.
- Label or name filter. The exact label identifies project containers
  even after a rename. A name prefix could also match unrelated runs.

## Decision

Use the Docker CLI with Linux amd64 images. Give each run a unique
agent-smith-<run_id> name and the exact label agent-smith=1. Use
/testbed as the working directory and TESTBED_PATH. No host mount is
needed. The agent runs on the host as described in ADR-0009.

The CLI uses the selected Docker context or `DOCKER_HOST`. The agent
does not hard-code a socket. On Linux the default endpoint
`/var/run/docker.sock` usually points to the system daemon.
For direct rootless runs select the rootless context or export
`DOCKER_HOST=unix://${XDG_RUNTIME_DIR}/docker.sock` in the default context.
When `DOCKER_HOST` is unset, `grader_env` in `benchmarks/moulinette.py`
sets it for the grader if it finds the user socket.

The container runs `timeout 960 sleep infinity` with `--rm`.
Docker removes it when PID 1 exits even if the agent has disappeared.
The caller must set `selfdestruct_s` above its remaining task budget.
The default 960 s covers the 900 s limit. Keep the startup sweep age
above the longest planned lifetime. With the host and daemon clocks
in sync, 30 minutes (1800 s) protects runs lasting up to 960 s.

Image pulls have a separate 1800 s default. T24 can shorten the pull
timeout to fit its remaining budget.

Track only IDs returned by successful launches. Explicit removal and
normal interpreter exit clean up those IDs. On SIGTERM, bound the whole
cleanup attempt, ignore repeated SIGTERM and exit with status 0.
SIGINT follows normal interpreter cleanup. A startup sweep targets only
labeled containers older than 30 minutes. Use immutable IDs throughout
so a reused name cannot redirect removal. Skip uncertain timestamps.
Manual cleanup with a zero threshold also targets active labeled runs.

## Consequences

Use GNU coreutils `timeout` and `sleep` in the image. Some BusyBox
versions reject `sleep infinity`. If a launch completes after the CLI's
30 s wait, the agent has no ID to track. The container timer and
`--rm` still apply. A hard kill can leave a container running
until its timer expires. The timer assumes a working
Docker engine. A failed sweep warns on stderr and cannot block startup
indefinitely. Manual cleanup can interrupt other concurrent project
runs, so reserve it for a deliberate reset.

Verify with real Docker launches, normal exit, SIGTERM, SIGKILL with a
five-second timer and no sweep, and selective cleanup. Use controlled
Docker responses to check daemon failures and malformed timestamps.
