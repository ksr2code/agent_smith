# ADR-0003: Host sandbox with SWE-bench tools bridging into Docker

- Status: Accepted — ratified via PR #23 review (both members), 2026-12-25
- Review: Both team members (T21: accepted by both)
- Scope: T22, T23, T24
- Sources: PROJECT_PLAN.md §2 (ADR row 0003), IMPLEMENTATION_PLAN.md T21

## Context

A SWE-bench task is solved inside an instance's repository — the
"testbed" — that exists in the grader's x86_64 evaluation image. The
agent itself is plain Python started from the repository root: the
loop, the LLM client, the MCP client and the restricted Worker
subprocess. The MBPP chain already runs that way on the host: the
Worker is a killable subprocess with its own memory limit (ADR-0001),
tool calls cross into the parent (ADR-0002), and the SWE-bench tools
are thin functions over one typed I/O backend that already work
standalone on a local `TESTBED_PATH` (ADR-0009). T21 settles where each
piece runs once the instance repository is available only inside a
container.

Constraints:

- The grader tests the tools standalone, before and without our Docker
  setup (PROJECT_PLAN §2, row 0009), so the local mode stays the
  default and never depends on Docker.
- The evaluation images are x86_64-only and gigabytes in size; a
  development host may have another architecture, where the image runs
  under emulation.
- A task has 900 seconds in total, and the agent must write an honest
  `solution.json` even when the image cannot be made ready in time.
- Cleanup must never depend on the agent surviving (row 0008).

## Options considered

(a) Run the agent inside the container: mount the repository into the
    instance container, or install the agent into the image, and run
    the loop, the sandbox and the tool server there. The host would
    only start the container and collect the result. One process tree
    and no bridge. But the agent's dependencies, the sandbox's code
    included, must exist in every evaluation image; the standalone
    local mode stops being what the agent itself uses; and on a
    non-x86_64 host every step of the agent runs under emulation, the
    model calls included.
(b) Keep the agent on the host and bridge the tools into the
    container: the loop, the clients and the Worker stay where they
    are, and each tool call becomes one `docker exec` into the instance
    container through the backend hook ADR-0009 already defines. A
    process boundary on every tool call (one fresh `exec` per call, so
    a tool gathers what it needs in a single execution), and two
    filesystems to keep apart: the host's and the container's.
(c) Bridge at the MCP layer: run the same tool server
    (`mcp_tools_swebench.py`, local backend, `TESTBED_PATH=/testbed`)
    inside the container and connect to it over stdio (`docker exec -i`)
    or HTTP. No second implementation, and the outputs are the same by
    construction. But the MCP runtime must exist in every evaluation
    image — the dependency objection raised against (a), lighter; the
    server's one-process-per-task lifecycle is tied to the container;
    matching and formatting then run under emulation on a non-x86_64
    host; and the call bypasses the hook ADR-0009 defined, where Docker
    mode is a second backend behind the local one.
(d) A bind-mounted checkout: the agent stays on the host, the file
    tools keep the local backend on a host directory mounted into the
    container at `/testbed`, and only `run_tests` and the evaluation
    script go through `docker exec`. Fewer executions for file
    operations, but the container then works on the host's view of the
    repository — ownership and symbolic links differ between the two
    sides — and the testbed the tools edit is no longer the checkout
    the grader's image provides.

## Proposed decision

Option (b) (PROJECT_PLAN §2 ADR row 0003).

- Host sandbox + tools bridging into Docker. Nothing of the agent
  moves into the image. The tools stay local-first: they run
  standalone against a `TESTBED_PATH` on the host, and `AGENT_CONTAINER`
  switches every tool to `docker exec` in that container (T23). The
  host keeps control: budgets, deadlines, the kill on timeout and the
  memory limit are applied by the same code as in MBPP.
- Emulation stays out of the sandbox's way. On a non-x86_64 host only
  the `docker exec` calls cross into the emulated image; the loop and
  the Worker never run under emulation.
- `allowed_directories` stay nominal: `/testbed` and `/tmp/agent` name
  container paths. In Docker mode confinement is lexical, because the
  container is the isolation boundary and the host filesystem is never
  consulted (T23); in local mode the backend's own checks apply
  (ADR-0009).
- The environment reaches the tool server on one channel only: the
  CLI exports `AGENT_CONTAINER`, `TESTBED_PATH` and `EVAL_SCRIPT_PATH`
  around the connect call, and the stdio client hands the server its
  filtered copy of the environment (T24). The local path unsets
  `AGENT_CONTAINER` explicitly.

## Consequences

- T22 (container lifecycle), T23 (the Docker backend) and T24 (the
  SWE-bench CLI) build on this decision. T23 is to prove the bridge
  with its test that both modes produce the same outputs — the same
  except, as ADR-0009 notes, where an output carries a path (the host
  and container prefixes differ). No prototype preceded this decision:
  options (a) and (c) are ruled out by accepted architecture —
  ADR-0001's host-side enforcement and ADR-0009's standalone-first
  single backend — not by feasibility.
- T23's builder inherits the Docker consequences ADR-0009 lists: a
  base-commit cache keyed by container identity (the in-container root
  is the same string across tasks), the symlinked-testbed asymmetry
  between local `resolve()` and lexical Docker confinement, and one
  server process per task.
- Every tool call pays a process start inside the container, so tools
  that need many files gather them in one execution (T23).
- Container cleanup is a separate concern with its own record (row
  0008, T22): self-destructing containers, a startup sweep and a fast
  SIGTERM handler.
- The image pull is part of the task's time budget. When the image is
  not present locally, the CLI pulls under a self-imposed cap and, on a
  slow or cold pull, aborts gracefully with an honest `solution.json`
  instead of dying at the deadline (T24).
