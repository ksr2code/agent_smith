# ADR-0004: Action formats
- Status: Accepted — ratified via PR #5 review comment (both members), 2026-12-06
- Date: 2026-11-24
- Deciders: A + B (pre-aligned in PROJECT_PLAN §2, committed 95c6169)

## Context

The agent loop executes exactly one piece of code per step, but models
wrap that code in dialect-specific containers. Our prompts demand a
python-tagged fenced block; other model families answer with Hermes
`<tool_call>` JSON, Anthropic `<invoke>`/`<parameter>` XML, or ReAct
`Action:`/`Action Input:` lines despite the prompt. The benchmark bar
requires breadth across models (several models over several
providers), so the loop needs one extraction contract that accepts
what the fleet actually emits — while every deviation from the
prompted format stays observable instead of silently reshaping the
arguments.

## Options considered

(a) Prompt-only discipline: demand one python-tagged fenced block and
    treat any other shape as a failed step — brittle across the
    fleet; dialect drift and mid-block truncation (e.g. a
    `max_tokens` cut) would discard usable code steps.

(b) Converters per dialect with one normalization target: parse what
    the model actually emitted, convert every tool-call dialect to a
    single canonical call line, and label every repair or coercion.

## Decision

Option (b). Python code blocks are the primary action format;
converters cover XML, Hermes JSON, and ReAct (PROJECT_PLAN §2 ADR row
0004). The extractor applies a first-match-wins priority ladder,
searching inside surrounding prose:

1. closed python-tagged fence -> ok;
2. unclosed python-tagged fence (reply cut mid-block) -> malformed,
   partial code retained, truncation reported;
3. closed plain fence without a language tag -> ok;
4. Hermes `<tool_call>` JSON object with "name" and "arguments" ->
   ok; trailing commas are repaired, and the repair is reported;
5. Anthropic `<invoke>`/`<parameter>` XML -> ok; string parameter
   values that are pure integers or floats are coerced to numbers so
   the generated call is type-correct, and the coercion is reported;
6. ReAct `Action:`/`Action Input:` lines -> ok for a JSON-object
   Action Input; a non-dict Action Input is malformed.

Every tool-call dialect normalizes to `result = name(**args)`.
Repairs are always labeled.

## Consequences

- The ladder order is fixed as above: fences before Hermes JSON
  before XML before ReAct; the first python-tagged fence wins (the
  prompts demand one block per step, so the extractor never skips
  ahead to a later fence).
- One canonical call line, `result = name(**args)`, reaches the
  worker regardless of which dialect the model used.
- Repairs are never silent: trailing-comma repair and numeric
  coercion append a note to `explanation`; a clean match carries
  `explanation: None`.
- An unclosed python-tagged fence yields `malformed` WITH the partial
  code: the loop can proceed with a reported truncation instead of
  dropping the step outright.
- Tool-call JSON that fails to parse even after trailing-comma repair
  is `malformed` with the parser's failure reason in `explanation`.
- An empty block is `malformed` with no salvageable code; a tagged
  fence's closing marker never anchors a plain-fence match (the first
  genuine plain fence wins; a lone tagged fence is `no_block`); and a
  call name that is not a Python identifier is `malformed` in every
  tool-call dialect.
- Fences tagged with languages other than python and other
  unrecognized shapes are `no_block` (nothing to extract) rather than
  guesses.

## Amendment (2026-11-24, extractor review round 3 — pre-ratification)

- XML parameter values are entity-decoded (`html.unescape`) before
  numeric coercion.
- The trailing-comma repair is string-aware: comma-plus-brace
  sequences inside string literals are never mutated.
- ReAct Action Input may span multiple lines; the first JSON value
  wins and trailing prose is ignored.
- Uniformly-indented fence content is dedented (common prefix only)
  so list-nested blocks extract clean top-level code.
- Accepted python-tag spellings: python, python3, py —
  case-insensitive, optional spaces after the marker; invoke and
  parameter tags accept an optional `antml:` prefix and single-quoted
  name attributes.
- Non-finite numbers (NaN/Infinity) in arguments and keyword tool
  names are `malformed` in every tool-call dialect.

## Amendment (2026-12-03, PR #5 partner review — pre-ratification)

- A closing fence must be a fence LINE (a line starting with
  optional whitespace then the marker); a marker in the middle of a
  line of code — including inside a string literal — never closes a
  block. A fence is a run of three or more backticks; a shorter bare
  fence line (e.g. three backticks) inside a block opened with a
  longer run still closes it. For python-tagged and plain blocks
  alike, the closer is the
  first fence line at which the content before it lexes as complete
  Python (tokenize; an unterminated string or bracket, or an
  indentation error, means not complete); if no fence line does, the
  first fence line closes (the previous behavior); with no fence
  line at all the python block stays malformed-with-partial.
- An unclosed XML `<parameter>` tag is malformed naming the
  parameter ("parameter 'x' is missing its closing tag") instead of
  silently dropping the argument; a parameter body never spans
  another parameter opening tag (tempered pattern). An unclosed
  `<invoke>` block is malformed ("invoke block is missing its
  closing tag") instead of falling through to `no_block`.
- The usable-name check and the non-finite check are applied
  uniformly through one shared builder that every tool-call dialect
  (Hermes, Anthropic XML, ReAct) funnels through before
  normalization, so a dialect cannot forget a check (an XML value of
  `1e999` previously coerced to Infinity and was rendered as a bare
  identifier, labeled ok).
