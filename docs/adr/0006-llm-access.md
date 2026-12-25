# ADR-0006: LLM access via one OpenAI-compatible client
- Status: Accepted — ratified via PR #4 review comment (both members), 2026-11-23
- Date: 2026-11-20
- Deciders: A + B (pre-aligned in PROJECT_PLAN §2, committed 95c6169)

## Context

T15–T20 need chat completions from free-tier providers whose keys
throttle per minute and whose quotas burn fast. Providers differ in
endpoint, key environment variables, and model naming. The agent
loop (T18) must not know any of it, and the grader warns when one
run logs multiple model names — so a fallback switch may change
endpoints, never the reported model name.

## Options considered

(a) One provider SDK per provider — N dependencies and N failure
    modes; the free-tier providers we target have no synchronous
    Python 3.10 SDK.

(b) Orchestration libraries (LangChain and friends) — banned by the
    subject; the graded code must be ours.

(c) One OpenAI-compatible HTTP client behind our interface, with a
    canonical-name → per-provider alias map and multi-key rotation.

## Decision

Option (c), implemented in T15 as `llm/client.py`. Providers are
declared in `models_json` (endpoint, ordered API-key env-var names,
canonical→alias map); the client rotates keys within a provider,
falls through to the next provider serving the same canonical
model, and always reports `model_name` as the canonical name.

## Consequences

- Canonical-name invariant: fallback changes `api_url`, never
  `model_name`.
- Error ladder: 429 → rotate to the next key immediately (rotation
  is the backoff); 401/402/403 → the key is exhausted permanently;
  ≥500 and transport errors → exponential backoff (1 s base) on the
  same key, with a five-attempt cap that yields the key back to the
  ring; other 4xx → `LLMError` with the provider's message.
- When the last provider's keys exhaust by rate limiting, the ring
  resets once, waits one backoff, and retries once — per-minute
  windows reopen; after that, exhaustion is final.
- Pacing: ≥4 s between consecutive requests, so a 10-step task does
  not throttle itself; the read timeout is 110 s (connect 10 s) —
  the httpx 5 s default starves slow reasoning models.
- Honest usage: counters come from the top-level `prompt_tokens`/
  `completion_tokens` only (detail fields are subsets — never added
  on top); missing usage is estimated at chars/4 and flagged
  `estimated` in `usage_raw`.
- Keys exist in code only as env-var NAMES; values are resolved at
  construction (`.env` parsed with the stdlib, real environment
  wins) and are never logged or rendered in errors. A provider with
  zero resolved keys warns at construction (naming the env-var
  names) and the exhaustion error says so, instead of a generic
  request-failure message.

- Ring reopen semantics: rate windows are per-minute, so every
  `generate()` call reopens rate-limited keys first — a 429 (and a
  capped 5xx streak, which yields the key back as rate-limited)
  only benches a key for the current call. Auth rejections
  (401/402/403) retire the key permanently; no reset ever reopens
  it.

- Partial usage: a count that is absent (or `None`) while the
  block itself is non-empty is estimated at chars/4 and listed in
  `usage_raw["estimated_fields"]`; a present count — including a
  literal 0 — is reported verbatim, so genuine under-reporting
  stays visible to `sanity_check_usage`. An unparseable count
  value raises `LLMError` naming the provider and the field,
  matching the malformed-response handling.

- Deadline contract: `generate(..., deadline=...)` takes an
  absolute `time.monotonic()` timestamp (the caller computes the
  task deadline once per task and passes it to every call). While
  time remains, waits and each attempt's HTTP timeout are capped to
  the remainder; at expiry no new attempt starts and the call
  raises `LLMDeadlineExceeded` (an `LLMError`) — budget death is
  distinguishable from provider exhaustion. `None` keeps the
  unbounded default behavior.

- Pacing is wall-clock-aware: the client records when each request
  completed and at call entry sleeps only the remainder of the
  interval — a call long after the previous one sleeps nothing.

## Amendment (2026-11-24)

Live verification of the shipped client (docs/log.md) and the T15/T16
cross-review refine two points of the error ladder above; the
architecture (rotation + fallback, canonical name, deadline model) is
unchanged:

- OpenRouter :free endpoints transiently return HTTP 400 "Provider
  returned error" for upstream failures — empirically observed on
  the :free pool, with identical payloads succeeding on retry. Such
  a 400 (message matched as a case-insensitive substring, so one
  wording change upstream cannot disable the retry) is retried with
  the same exponential ladder and cap as ≥500; all other 400s still
  fail fast as `LLMError` with the provider's message.
- Exact attempt semantics: up to SIX attempts per key — the initial
  request plus five backoff retries of 1, 2, 4, 8, 16 s (31 s total)
  — before the key is yielded back to the ring. The ladder text
  above says a five-attempt cap; the shipped (tested) code counts
  the initial attempt separately.

## Amendment — 2026-12-24: an explicit endpoint is bound to one provider

An endpoint override (`--provider-url`) keeps only the provider(s)
whose configured `api_url` matches it — or the one named by the new
`--provider` flag — and drops the rest from the client: a fallback
must never carry one provider's credential (and model alias) to
another provider's endpoint.

## Amendment — 2026-12-24: reasoning tokens are counted once

Subject VI.1 caps a benchmark run on tokens, cumulative across
iterations, and counts thinking/reasoning tokens from reasoning
models "just like all other tokens". The client therefore counts
reasoning exactly once — never twice, never dropped. This refines
the "Honest usage" consequence above: detail fields stay subsets that
are never added on top, except for the one rule below.

The rule `LLMClient._parse_response` applies: `output_tokens` is the
provider's top-level `completion_tokens` verbatim whenever the count
is present, and a literal 0 stays 0; a missing count is estimated at
characters/4 and named in `estimated_fields`;
`completion_tokens_details.reasoning_tokens` is added on top only
when it is an int — never a bool — strictly larger than
`completion_tokens`, a count that cannot be a subset and therefore
signals that the provider reported reasoning separately; otherwise
the detail stays untouched, because it is already inside
`completion_tokens`.

Per-provider check of the OpenAI-compatible usage objects against
that rule, from each provider's official documentation (December
2026); tests in `tests/test_llm_client.py` pin all four shapes:

| Provider | How its usage object carries reasoning | Reported | Source |
| --- | --- | --- | --- |
| openrouter | `completion_tokens_details.reasoning_tokens`, documented as a breakdown of `completion_tokens` — subtracting it yields the visible output | subset | https://openrouter.ai/docs/best-practices/reasoning-tokens |
| groq | no reasoning field: reasoning leaves via the message (`reasoning_format`, `include_reasoning`), and the documented chat-completion usage object lists only top-level counts and timings | not documented | https://console.groq.com/docs/api-reference#chat-create and https://console.groq.com/docs/reasoning |
| google | the OpenAI-compatibility page documents thinking control (`reasoning_effort`, `extra_body`) but no reasoning field in `usage`; thought tokens are counted only in the native `thoughts_token_count` | not documented | https://ai.google.dev/gemini-api/docs/openai and https://ai.google.dev/gemini-api/docs/generate-content/tokens |
| nvidia | `usage.completion_tokens_details.reasoning_tokens`, with "`completion_tokens` remains the combined total of reasoning tokens and content tokens" | subset | https://docs.nvidia.com/nim/large-language-models/2.0.10/get-started/advanced/get-started-nemotron-3.5-lightning |

Checked live on 2026-12-24 with the measured model and the default
request: the native API returned no `thoughtsTokenCount` on three
prompts, and `completion_tokens` equalled the native
`candidatesTokenCount` each time.

No configured provider documents reasoning as a count separate from
`completion_tokens`, so the rule above needs no per-provider cases.
Known limitation: a provider that reported reasoning separately with
a count not larger than `completion_tokens` would be under-counted —
the numbers alone cannot tell subset from separate in that case, and
adding such a provider needs an explicit per-provider setting first.
