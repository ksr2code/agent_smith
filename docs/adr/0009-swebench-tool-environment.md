# ADR-0009: SWE-bench tool environment
- Status: Accepted — ratified via PR #6 review comments (both members), 2026-12-18
- Date: 2026-12-07
- Deciders: A + B (pre-aligned in PROJECT_PLAN §2, committed 95c6169)

## Context

The SWE-bench tools (`mcp_tools_swebench.py`, T10) edit, search, and
run code inside a subject repository (the "testbed"): standalone on
the local machine for the grader (before and without our Docker
setup), later a container mode behind `AGENT_CONTAINER` (T23). The
output formats are pinned by the prompts, the feedback loop, and our
tests, the patch is the submitted solution, and the agent runs under
a tight budget: every output must be complete or honestly bounded,
and every wait must terminate.

## Options considered

(a) Tools do their own file and process access: a Docker mode would
    touch every tool's logic, and outputs would drift between modes.
(b) Thin tools over one typed I/O backend (a `typing.Protocol`):
    matching, formatting, and caps host-side; Docker mode is a
    second backend behind local mode.

## Decision

Option (b) (PROJECT_PLAN §2 ADR row 0009).

- Tool bodies handle only strings and Backend operations — no
  `Path`, no resolve or is-dir checks, no subprocess. `get_backend()`
  returns the Protocol and re-reads `TESTBED_PATH` on every call
  (the root is never cached); it is the single Docker hook.
- Confinement: every path argument is a display path `confine()`
  normalizes under the testbed root; symlink and dot-dot escapes
  (including intermediate symlinked directories and search-scope
  file symlinks) are tool errors, and existence is checked against
  the backend's own filesystem. Only REGULAR files are read,
  written, or searched (named pipes block on open and would wedge
  the event loop).
- Pinned formats: `read_file` numbers lines cat -n style; the search
  tools print `/abs/path.py:<line> <content>`, sorted by path and
  line, capped at `SEARCH_HIT_CAP` hits. `search_code` rejects
  nested variable repetition, and likewise an ambiguous quantified
  alternation (alternatives where one can match a prefix of the
  other, e.g. `(a|aa)+` — exponential backtracking on a single long
  line wedges the event loop). The guard family covers the common
  shapes but is not complete: exotic lookahead-constructed ambiguity
  remains possible, and a hard wall would require a killable match
  worker process, deliberately not built — the backtracking engine
  has no timeout, so these guards are cheap, not complete. It also
  skips lines over `SEARCH_LINE_CAP`, noted at the end. Lines split
  on the newline only (one trailing CR stripped) so numbers match
  Python's; parsing strips one leading BOM, parsing only.
- Process capture: daemon reader threads drain the pipes to EOF,
  keeping `STREAM_CAP_BYTES` per stream and counting the rest in
  `dropped_bytes`; a timeout kills the process group, bounds the
  drain to `DRAIN_GRACE_S`, and abandons still-alive readers (the
  result carries an abandoned flag). Streams decode as UTF-8 with
  errors replaced, no newline translation; `strict=True` makes
  invalid UTF-8 a tool error. A timeout is an observation
  (`CommandTimeout` with partial output), not a tool error — only
  service or configuration failures are. `run_tests` reports the
  exit code plus the last `TAIL_CHARS` characters; `run_command`
  reports STDOUT/STDERR sections capped at half `OUTPUT_CAP`
  (stdout head, stderr tail), markers appended after the caps;
  children never see variables whose name contains `API_KEY`
  (case-insensitive), and a NUL byte in any path is a tool error.
- `edit_file` replaces every occurrence (empty `old_str` is a tool
  error), writes before the checks, and reports count, syntax, and
  NEWLY undefined names for `.py` files (star imports skip the lint;
  module dunders are known). On a consistently-CRLF file it converts
  bare line feeds in the arguments, so CRLF endings survive and
  already-CRLF text is never double-converted; a zero-match error
  quotes the original argument.
- `list_files` shows root-relative sorted paths with `.git` filtered
  as a component; the tool layer applies the fnmatch pattern, the
  `LIST_LIMIT` cut, and the markers; it prunes ONLY `.git`, while
  the search scope also prunes `PATCH_IGNORE` directories.
- `get_patch` requires the testbed to BE its repository's top level
  (git searches upward; a nested testbed must never touch the outer
  repository). The patch is the working tree against the commit HEAD
  pointed to when the backend was FIRST created for the root (eager,
  once per root per process; a confirmed unborn HEAD caches None
  permanently; unknown failures retry); with no base commit it diffs
  against git's empty tree. Untracked files are intent-to-add
  (`git add -N`, `--literal-pathspecs`, chunked) after PATCH_IGNORE
  entries are dropped; the diff pins `core.fileMode=false`,
  `diff.noprefix=false`, `diff.mnemonicPrefix=false`,
  `diff.renames=true`, `diff.context=3`, `core.autocrlf=false`,
  `--no-color --no-ext-diff --no-textconv`, strict UTF-8; the patch
  is verbatim, never truncated, over `PATCH_CAP` a tool error.

## Consequences

- Behavior is identical across modes by construction: the backend is
  the only place that knows how files are read or processes run, and
  T23 must reproduce the operation contract rather than invent new
  formats. Outputs carrying a path cannot be byte-identical (host-
  vs container-absolute prefixes), and a symlinked testbed path is
  the one place where local mode canonicalizes through `resolve()`
  while Docker confines lexically — the T23 handoff must account
  for it. Confinement is per-call: repointing `TESTBED_PATH`
  between calls takes effect on the very next call.
- A sync tool call occupies the event loop (measured on the
  installed SDK): a concurrent HTTP session is not served until it
  returns; the agent loop calls tools sequentially, and every wait
  is bounded. The server runs ONCE PER TASK (T23/T24 keep one
  process per task), and a Docker base-commit cache MUST be keyed
  by container identity: the in-container root is the same string
  across tasks, and a stale base yields a wrong patch.
- A tool error (FastMCP `isError`) is the single failure shape for
  escapes, missing or undecodable files, non-regular files, non-root
  testbeds, invalid patterns, over-cap patches, and git failures; a
  child-command timeout is not on that channel.
- Documented limits: binary files are not representable in the text
  diff; intent-to-add leaves entries in the index (a later call is
  unaffected; truly concurrent calls can collide on the index lock);
  a descendant that outlives a normal exit is neither reaped nor
  killed, and a call waiting on one costs the drain grace.
