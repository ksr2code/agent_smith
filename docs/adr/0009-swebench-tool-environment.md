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
environment runs them, because the agent's prompts, the feedback
loop, and our own tests pin the exact output formats — the same
shapes and formatting in every mode; absolute path prefixes reflect
each mode's root. The patch the
tools produce is the submitted solution, and the agent runs under a
tight token and time budget, so every tool output must be complete
or honestly bounded, and every wait must terminate.

## Options considered

(a) Tool functions do their own file and process access: every tool
    would embed open()/subprocess calls with environment-specific
    flags; a Docker mode would mean touching every tool's logic, and
    outputs would drift between modes.

(b) Thin tools over one typed I/O backend: matching, formatting, and
    output caps live host-side; all file and process access goes
    through one backend object with a typed contract (a
    `typing.Protocol`). Local mode is the default backend; Docker
    mode is a second backend selected by the `AGENT_CONTAINER`
    environment variable.

## Decision

Option (b) (PROJECT_PLAN §2 ADR row 0009: tools run locally on
`TESTBED_PATH` by default; Docker via the `AGENT_CONTAINER` env —
the grader tests the tools standalone, before and without our Docker
setup).

- The nine tools are thin, and tool bodies handle only strings and
  Backend operations — no `Path`, no resolve or is-dir checks, no
  subprocess. Root validation, confinement, existence checks,
  root-relative derivation, and process execution all live behind
  the backend. `get_backend()` is annotated to return the Protocol
  (not the concrete class); it re-reads `TESTBED_PATH` through the
  factory on every call — the root is never cached — and it is the
  single place a Docker backend hooks in.
- Confinement: every path argument is a display path that
  `confine()` normalizes under the testbed root; escapes (symlinks
  and dot-dot, including intermediate symlinked directories and file
  symlinks in the search scope) are denied with a tool error. Local
  mode resolves against the host root; existence is checked against
  the backend's own filesystem. Only REGULAR files are read, written
  or searched: named pipes and other specials block on open, and one
  such file would wedge the server's event loop.
- Pinned output formats: `read_file` numbers lines cat -n style
  (`<n>: <line>`); the three search tools print
  `/abs/path.py:<line> <content>` — one match per line, sorted by
  display path and line, "No matches found" when empty. `search_code`
  is bounded against regular-expression blowup: patterns with NESTED
  variable repetition (a variable-count repeat inside another,
  through groups, alternations and lookarounds) are rejected with a
  tool error asking for a simpler pattern, and lines longer than
  `SEARCH_LINE_CAP` are skipped, noted at the end of the output.
  This is a cheap guard, NOT a complete bound: a pattern without
  nested repetition but with overlapping alternatives inside a
  repeat can still be slow. `find_references` needs no such guard —
  its pattern is an escaped name, so no quantifier exists. Line
  splitting splits on the newline character only (one trailing
  carriage return stripped per line), so line numbers match Python's
  own numbering, and parsing strips one leading byte-order mark —
  for parsing only, never for the file on disk.
- Process capture is bounded with a pinned decode policy: two daemon
  reader threads drain the pipes to EOF (reading whatever is
  available, never blocking on a full chunk), keep at most
  `STREAM_CAP_BYTES` per stream, and count the remainder in
  `dropped_bytes`; a timeout kills the whole process group and
  bounds the drain to `DRAIN_GRACE_S`, after which still-alive
  reader threads are abandoned with their captured bytes — the
  result carries an abandoned flag so the observation can say that
  output stopped early. Streams
  decode as UTF-8 with errors replaced and NO newline translation;
  a keyword-only strict flag turns non-UTF-8 output into a tool
  error. A timeout is an observation (`CommandTimeout` carrying the
  partial output), not a tool error — only service or configuration
  failures are tool errors.
- Tool observations shape those results: `run_tests` reports the
  exit code plus the last `TAIL_CHARS` characters; `run_command`
  reports STDOUT/STDERR sections capped at half `OUTPUT_CAP` each
  (stdout keeps its head, stderr keeps its tail), and any
  dropped-bytes marker is appended after the caps. `OUTPUT_CAP`
  bounds the CONTENT of an observation; labels and markers are added
  on top, so `run_command`'s report can slightly exceed it. Child
  environments never receive variables whose name contains
  `API_KEY` (case-insensitive). A path containing a NUL byte — which
  makes `resolve()` and `stat()` raise ValueError, not OSError — is
  a tool error wherever a path is resolved or stat'ed.
- `edit_file` replaces every occurrence (empty `old_str` is a tool
  error), writes the edit to disk before the checks, and reports
  count, syntax, and NEWLY undefined names for `.py` files only
  (star imports skip the lint; module dunder globals are known).
  On a consistently-CRLF file it converts bare line feeds in
  `old_str`/`new_str` via a lookbehind, so CRLF files keep their
  line endings and already-CRLF text is never double-converted; a
  zero-match error quotes the original argument.
- `list_files` shows root-relative paths, sorted, with `.git`
  filtered out as a path component (listing `.git` itself returns
  nothing); the tool layer applies the fnmatch pattern, the
  `LIST_LIMIT` cut, and the truncation markers. The list prunes ONLY
  the `.git` directory, while the search scope also prunes the
  `PATCH_IGNORE` directories, as the plan specifies.
- `get_patch` requires the testbed to BE the top level of its
  repository: git searches upward, and a testbed that is a plain
  directory inside another repository must never act on the outer
  repository's index or history — the tool raises an error and the
  base-commit capture treats that case as an unknown outcome (not
  cached). `get_patch` produces the working-tree state relative to the
  commit HEAD pointed to when the backend was FIRST created for the
  root (captured eagerly, once per root per process; a confirmed
  unborn HEAD caches as None permanently; unknown failures are
  retried). With no base commit it diffs against git's empty tree.
  Untracked files are intent-to-add (`git add -N` with
  `--literal-pathspecs`, chunked) after PATCH_IGNORE entries are
  dropped; the diff command pins `core.fileMode=false`,
  `diff.noprefix=false`, `diff.mnemonicPrefix=false`,
  `diff.renames=true`, `diff.context=3`, `core.autocrlf=false`,
  `--no-color`, `--no-ext-diff`, `--no-textconv`; the diff decodes
  strictly. The patch is returned verbatim, never truncated — over
  `PATCH_CAP` is an explicit tool error (protocol §5).
- Threading, measured on the installed SDK: a synchronous tool call
  occupies the server's event loop, so a concurrent streamable-HTTP
  session is not served until it returns; the agent loop calls
  tools sequentially, and every wait in this module is bounded.

## Consequences

- Tool behavior is identical in local and Docker modes by
  construction: the backend interface is the only place that knows
  how files are read or processes are run, and T23 must reproduce
  the same operation contract — same shapes and formatting; outputs
  that carry a path cannot be byte-identical, because local mode
  prints host-absolute paths and Docker mode prints
  container-absolute ones — rather than inventing new formats.
- The base-commit cache is per process per root, and the server is
  started ONCE PER TASK — T23 and T24 must keep one server process
  per task. A Docker backend's base-commit cache MUST be keyed by
  container identity: the in-container root is the same string
  across tasks, and a stale base yields a wrong patch.
- Confinement is a per-call property, not a startup property: if the
  grader repoints `TESTBED_PATH` between calls, the very next call
  resolves against the new root.
- A symlinked testbed path is the one place where byte-identity
  across modes is not guaranteed: local mode canonicalizes display
  paths through `resolve()`, while Docker mode confines lexically —
  the T23 handoff must account for it.
- A tool error (FastMCP `isError`) is the single failure shape for
  escapes, missing or undecodable files, non-regular files, testbeds
  that are not repository roots, invalid patterns, over-cap patches,
  and git failures — the agent sees one consistent failure channel;
  a child-command timeout is not on that channel.
- The API_KEY filter applies to every child process the tools spawn
  (test runs, command runs), defense in depth on top of the worker
  rule that already keeps keys out of the sandbox.
- Documented limits: binary files are not representable in the text
  diff; the intent-to-add step leaves entries in the index (a later
  call is unaffected; truly concurrent calls can collide on the
  index lock); a descendant that outlives a normal exit is neither
  reaped nor killed, and a call that waits on such a descendant
  costs the drain grace.
