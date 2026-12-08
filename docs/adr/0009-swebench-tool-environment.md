# ADR-0009: SWE-bench tool environment
- Status: Proposed
- Date: 2026-12-07
- Deciders: A + B (pre-aligned in PROJECT_PLAN §2, committed 95c6169)

## Context

The SWE-bench tools (`mcp_tools_swebench.py`, T10) edit, search, and
run code inside a subject repository (the "testbed"). Two very
different environments must be able to host that access: the local
machine (the grader tests the tools standalone, before and without
our Docker setup) and, later, a container (T23, Docker mode behind
`AGENT_CONTAINER`). The tool outputs must not depend on which
environment runs them, because the agent's prompts and the feedback
loop (and our own tests) pin the exact output formats.

## Options considered

(a) Tool functions do their own file and process access: every tool
    would embed open()/subprocess calls with environment-specific
    flags; a Docker mode would mean touching every tool's logic, and
    outputs would drift between modes.

(b) Thin tools over one swappable I/O backend: matching, formatting,
    and caps live host-side; all file and process access goes through
    one small backend object with a fixed operation contract. Local
    mode is the default backend; Docker mode is a second backend
    selected by the `AGENT_CONTAINER` environment variable.

## Decision

Option (b) (PROJECT_PLAN §2 ADR row 0009: tools run locally on
`TESTBED_PATH` by default; Docker via the `AGENT_CONTAINER` env).

- The nine tools are thin. Matching, formatting, and output caps are
  host-side and shared; ALL file and process access goes through one
  small I/O backend object. Local mode (T10) is the default. T23 adds
  a Docker backend selected by `AGENT_CONTAINER` without touching
  tool logic, so outputs stay byte-identical across modes.
- Local confinement: every path resolves under `TESTBED_PATH`, which
  is read from the environment on EVERY call — never cached, never
  hardcoded (`/testbed` is the grader's name for it, not ours).
  Confinement is `resolve()` then requiring the resolved path to
  equal the root or have the root among its parents; symlinks and
  dot-dot escapes are denied with a tool error.
- Pinned output formats (global constraints): `read_file` numbers
  lines cat -n style (`<n>: <line>`); the three search tools print
  `/abs/path.py:<line> <content>` — one match per line.
- `get_patch` returns a complete patch or an explicit error, never a
  truncated success value (protocol §5); a patch over `PATCH_CAP` is
  an explicit error.
- Child environments never receive variables whose name contains
  `API_KEY` (protocol §5).

## Rulings (2026-12-08, T10 seam review)

- A child-command timeout is an observation returned by the tool
  layer, not a tool error (protocol §5: only service or configuration
  failures are tool errors). The backend kills the child, drains the
  pipes, and raises an internal CommandTimeout carrying the partial
  stdout and stderr; each tool decides the shape of what it returns.
- Edits preserve line endings: file reads and writes use
  `newline=""` (no translation), so one edit of a CRLF file never
  rewrites the whole file.
- The syntax and lint checks of an edit apply to `.py` files only;
  other edited files report only the replacement count.
- `list_files` filters only the `.git` directory. PATCH_IGNORE keeps
  scoping the search scope (`iter_python_files`) and later the patch
  assembly, not the file listing.
- Transports: stdio is the default — running the module serves it;
  the single argument "http" serves streamable HTTP. Both run the
  same FastMCP app, so the tool surface is identical either way; the
  tool functions stay plainly importable for direct testing.

## Amendment (2026-12-08, T10 review — the seam is typed)

- The seam is a typed Protocol (`Backend`): `get_backend()` is
  annotated to return the Protocol (not the concrete class), still
  constructs `LocalBackend` and re-reads TESTBED_PATH through the
  factory on every call. It remains the single place a Docker
  backend hooks in.
- Tool bodies handle only strings and Backend operations — no
  `Path`, no resolve or is-dir checks, no subprocess. Root
  validation, confinement (returning display-path strings),
  existence checks, root-relative derivation, and process execution
  all live behind the backend.
- Enumeration order of `iter_python_files` is NOT part of the
  contract: the search tools collect their matches and sort them by
  display path and line number, so output is identical regardless of
  the backend's traversal order.
- The backend exposes `base_commit()`: lazily captured once per
  resolved root per process, via git run through the backend itself;
  None when there is no HEAD or the capture fails.

## Amendment (2026-12-08, T10 review round 2 — capture and edge cases)

- Child-process capture is bounded with a pinned decode policy: two
  daemon reader threads drain the pipes to EOF, keep at most
  STREAM_CAP_BYTES per stream (the remainder is counted and reported
  as dropped_bytes), stdin is written and closed before waiting, a
  timeout kills the process group and bounds the drain to
  DRAIN_GRACE_S, and stdout/stderr decode as UTF-8 with errors
  replaced and NO newline translation (a CRLF diff keeps its line
  endings). A strict flag makes non-UTF-8 output a tool error.
- read_file on an EMPTY file with the default start_line returns the
  empty string; any other start_line beyond the last line stays an
  error naming the line count.
- edit_file retries with CRLF forms of old_str/new_str when the
  literal LF form does not match a CRLF file, so read_file-normalized
  text can edit files that keep Windows line endings; the written
  lines keep CRLF everywhere.
- Search scope confinement: a .py file whose RESOLVED path escapes
  the testbed root (a file symlink pointing outside) is skipped by
  the search tools.
- Line splitting splits on the newline character only (one trailing
  carriage return stripped), matching Python's own line numbering;
  form feeds and vertical tabs no longer start lines. Parsing strips
  one leading byte-order mark — for parsing only, the file on disk
  is never altered.

## Amendment (2026-12-08, T10 review round 3 — the patch is complete)

- get_patch diffs from the commit HEAD pointed to when the backend
  was FIRST created for the root in this process: the capture is
  eager (at first construction, before the agent can commit), with
  the lazy accessor kept as fallback. Staged or committed agent work
  therefore never vanishes from the submitted patch, and a
  repository with no commits yet diffs without a base argument.
- The diff command pins the git settings that would otherwise change
  or break the patch: -c core.fileMode=false, -c diff.noprefix=false,
  -c diff.mnemonicPrefix=false, and --no-color --no-ext-diff
  --no-textconv. Every git call decodes strictly: a non-UTF-8 patch
  is an explicit tool error, never a silently corrupted one.
- Documented limits: binary files are not representable in the text
  diff, and the intent-to-add step leaves entries in the index (a
  later call is unaffected; truly concurrent calls can collide on
  the index lock).

## Amendment (2026-12-08, T10 review round 4 — patch and capture edges)

- Base-capture outcomes are classified: a commit and a confirmed
  unborn HEAD (git ran inside the repository but HEAD does not
  resolve) are cached permanently per root; an unknown failure (git
  missing, not a repository, timeout) is never cached and retried on
  a later construction. A repository that gains its first commit
  therefore never promotes the agent's own commit to the base.
- With no base commit, get_patch diffs against git's EMPTY TREE
  (obtained via `git hash-object -t tree --stdin` through the
  backend, so any hash algorithm works) instead of the index, so
  files staged before the first commit still appear.
- Strict decoding applies to the diff command only; the untracked
  listing decodes leniently and names containing the replacement
  character are skipped (such a name cannot exist in a UTF-8 patch,
  and an incidental artifact must not block the patch). The _git
  helper also raises when the capture dropped bytes, so a patch size
  can never be silently truncated.
- Threading, measured on the installed SDK: a synchronous tool call
  occupies the server's event loop — a concurrent streamable-HTTP
  session does not get served until it returns.

## Consequences

- Tool behavior is identical in local and Docker modes by
  construction: the backend interface is the only place that knows
  how files are read or processes are run, and T23 must reproduce
  the same operation contract (same return shapes, byte-identical
  outputs) rather than inventing new formats.
- Confinement is a per-call property, not a startup property: if the
  grader repoints `TESTBED_PATH` between calls, the very next call
  resolves against the new root. Nothing about the old root survives.
- A tool error (FastMCP `isError`) is the single failure shape for
  escapes, missing files, undecodable files, and over-cap patches —
  the agent sees one consistent failure channel.
- The API_KEY filter applies to every child process the tools spawn
  (test runs, command runs), defense in depth on top of the worker
  rule that already keeps keys out of the sandbox.
- In local mode, run_command and run_tests execute with the server
  process's own privileges: path arguments are confined to the
  testbed, but the shell itself is bounded only by the operating-
  system user. The container is the isolation boundary in Docker
  mode.
- In the installed SDK, synchronous tool functions run on the
  server's event-loop thread, so a tool call occupies the loop until
  it returns; every wait in this module is bounded, and the agent
  loop calls tools sequentially, so this is acceptable. A client
  that needs concurrent calls over streamable HTTP must account for
  it.
