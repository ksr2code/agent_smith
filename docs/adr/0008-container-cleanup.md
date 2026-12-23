# ADR-0008 — SWE-bench container lifetime

- Status: Proposed
- Date: 2026-12-23
- Owners: Systems and Architect

## Context

The grader can send SIGTERM and then SIGKILL to the agent and its
children. Docker manages containers separately. A Python finally block
cannot run after SIGKILL. A sweep alone would depend on another run.

## Decision

Use the Docker CLI with Linux amd64 images. Give each run a unique
agent-smith-<run_id> name and the exact label agent-smith=1. Use
/testbed as the working directory and TESTBED_PATH. No host mount is
needed. The agent runs on the host as described in ADR-0009.

The container runs timeout 960 sleep infinity with automatic removal.
Docker removes it when PID 1 exits even if the agent has disappeared.
The 960 seconds start at container launch and cover the 900 second
task limit plus a margin. Image pulls have a separate 1800 second
default. T24 can pass a shorter timeout within its remaining budget.

Track only IDs returned by successful launches. Explicit removal and
normal interpreter exit clean up those IDs. On SIGTERM, bound the whole
cleanup attempt and exit immediately. A startup sweep targets only
labeled containers older than 30 minutes. Use immutable IDs throughout
so a reused name cannot redirect removal. Skip uncertain timestamps.
Only an explicit zero threshold also targets active labeled runs.

## Consequences

The image must provide timeout and sleep. A hard kill can leave a
container running until its timer expires. The timer assumes a working
Docker engine. A failed sweep warns on stderr and cannot block startup
indefinitely. Manual cleanup can interrupt other concurrent project
runs, so reserve it for a deliberate reset.

Verify with real Docker launches, normal exit, SIGTERM, SIGKILL with a
five-second timer and no sweep, and selective cleanup. Use controlled
Docker responses to check daemon failures and malformed timestamps.
