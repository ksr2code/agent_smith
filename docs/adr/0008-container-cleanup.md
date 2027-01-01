# ADR-0008 — SWE-bench container lifetime

- Status: Accepted
- Date: 2026-12-23
- Owners: Systems and Architect

## Context

The grader can send SIGTERM and then SIGKILL to the agent and its
children. Docker manages containers separately. A Python finally block
cannot run after SIGKILL. A sweep alone would depend on another run.

## Options considered

| Chosen approach | Alternative considered | Why we chose it |
| --- | --- | --- |
| Docker CLI via Python's `subprocess` | Docker Python SDK | The standard library passes arguments directly without a shell or an extra dependency. |
| Timer inside the container | Watchdog process on the host | The timer keeps running even if SIGKILL stops the agent and its child processes. |
| Exact label `agent-smith=1` | Container name prefix | The label survives a rename. Unrelated containers can share a name prefix. |

## Decision

Use the Docker CLI with Linux amd64 images. Give each run a unique
agent-smith-<run_id> name and the exact label agent-smith=1. Use
/testbed as the working directory and TESTBED_PATH. No host mount is
needed. The agent runs on the host as described in ADR-0009.

### How Docker finds the service that manages containers

The Docker command-line tool (CLI) sends requests to a background service
called the Docker daemon. Creation, tool calls and cleanup must reach the
same daemon. A container ID identifies the container on that daemon.

On Linux, the CLI can communicate with the daemon through a local socket.
The system daemon usually listens at `/var/run/docker.sock`. A rootless
daemon runs as a regular user and listens on that user's own socket.
Hard-coding the system socket could make cleanup miss the user's containers.

A Docker context stores an address under a name. `DOCKER_HOST` provides
the address directly. The CLI selects the address for each command.

```mermaid
flowchart TD
    A["Direct run"] --> B["Inherit the user's environment"]
    C["Automated evaluation"] --> D["grader_env() copies the environment"]
    D --> E{"Is DOCKER_HOST set?"}
    E -->|Yes| F["Keep the existing address"]
    E -->|No| G["default_docker_host() checks the user runtime directory<br/>First Docker, then Podman"]
    G -->|Socket found| H["Set DOCKER_HOST in the copy"]
    G -->|Neither found| I["Leave DOCKER_HOST unset"]
    F --> J["Start the grader with this copy"]
    H --> J
    I --> J
    B --> K["Docker CLI selects the first available setting"]
    J -->|When a process calls Docker| K
    K --> L["1. DOCKER_CONTEXT selects a named context<br/>2. DOCKER_HOST gives the address directly<br/>3. Otherwise use the current context"]
    L --> M["Connect to the selected Docker daemon"]
```

For direct rootless runs, select the rootless context or export
`DOCKER_HOST=unix://${XDG_RUNTIME_DIR}/docker.sock` in the default context.
For evaluation, `grader_env()` in `benchmarks/moulinette.py` prepares a
fresh copy for each launch. It leaves the parent shell unchanged and
uses existing sockets.

### Container lifetime and cleanup

The container runs `timeout 960 sleep infinity` with `--rm`.
Docker removes it when PID 1 exits even if the agent has disappeared.
The caller must set `selfdestruct_s` above the remaining task budget.
The startup sweep threshold must exceed the longest planned container
lifetime. The example assumes the host and daemon clocks agree.

If the task exceeds its time limit, the [grader](../grader-notes.md#run-agent-kill-behavior-observed)
sends SIGTERM to the agent's process group. The agent can still remove
its containers. If processes remain after the grader's 10 s grace period,
the grader sends SIGKILL. Python cannot run cleanup after SIGKILL.

```mermaid
flowchart TD
    A["Task budget: up to 900 s (15 min)<br/>The container timer starts at launch"] --> B{"How does the task end?"}
    B -->|Task finishes| R["Call container.remove()"]
    R -->|Removed| C["Done"]
    R -->|Still owned at normal exit| P
    B -->|Normal Python exit or SIGINT| P["atexit calls _cleanup() for remaining owned IDs"]
    B -->|SIGTERM| T["terminate() ignores repeated SIGTERM<br/>and tries to remove owned containers"]
    T --> X["Exit with status 0 via os._exit(0)<br/>Skip atexit"]
    X --> Q{"Container removed?"}
    P --> Q
    Q -->|Yes| C
    Q -->|No| D["At 960 s (16 min) after launch<br/>the timer exits and Docker applies --rm"]
    B -->|SIGKILL| K["No Python cleanup can run"]
    K --> D
    D -->|Removed| C
    D -->|Still present| E["At a later startup, check containers<br/>with the agent-smith=1 label"]
    E --> F{"How old is the container?"}
    F -->|More than 30 minutes| G["Try to remove the container by ID"]
    F -->|30 minutes or less| H["Do not delete the container during this sweep"]
    F -->|Age unknown| H
```

The 960 s timer starts at launch. A startup sweep runs when another task
starts. Crossing 30 minutes does not trigger a sweep by itself.

Image pulls have a separate 1800 s default. T24 can shorten the pull
timeout to fit its remaining budget.

Track only IDs returned by successful launches. Explicit removal and
normal interpreter exit clean up those IDs. The SIGTERM handler allows up to
2 s per removal within a 4 s budget. A 5 s alarm forces the agent to
exit if cleanup stalls. Exit status 0 does not guarantee removal.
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
