# log

## 2026-11-20 — T15 real-call verification

One real tiny call per canonical model through `LLMClient`
(`messages=[{"role": "user", "content": "Reply with exactly: ok"})`,
`max_tokens=8`, no retries needed anywhere). Provider = first entry
of the canonical's provider chain (fallback never triggered — no
request failed). Prompt "Reply with exactly: ok" plus
`max_tokens=8` makes `finish_reason: length` on reasoning-style
models expected: they spend the whole budget on hidden thinking.

| canonical | provider (alias) | in/out tokens | est. | finish | latency | sanity |
|---|---|---|---|---|---|---|
| qwen3-235b | openrouter (qwen/qwen3-235b-a22b-2507) | 13/2 | no | stop | 0.84 s | ok |
| deepseek-v3 | openrouter (deepseek/deepseek-chat) | 8/2 | no | stop | 0.85 s | ok |

Both rows above are PAID models, kept for the historical record:
on 2026-11-20 they were replaced after the subject §V.6.1 free-only
rule was caught — qwen3-235b → gpt-oss-120b@groq; deepseek-v3 →
particle-1@openrouter:free (that alias verified 429 twice on the
shared free pool; slot held open, no substitution invented).
| nemotron-3.5-lightning | openrouter (nvidia/nemotron-3.5-lightning:free) | 21/8 | no | length | 0.57 s | DIVERGENCE: 8 tokens reported, empty visible text (hidden reasoning) |
| qwen3.8-27b | groq (qwen/qwen3.8-27b) | 17/2 | no | stop | 0.10 s | ok |
| gemini-3.5-flash-lite | google (gemini-3.5-flash-lite) | 6/1 | no | stop | 7.05 s | ok |
| gemini-3.5-flash | google (gemini-3.5-flash) | 6/0 | no | length | 8.03 s | ok — 0 reported, 0 visible; budget consumed server-side, watch at real budgets |
| gemma-4-31b-it | nvidia (google/gemma-4-31b-it) | 18/2 | no | stop | 71.4 s | ok |

Notes:

- Every response's `model_name` stayed CANONICAL; no key material
  appeared anywhere (keys travel in Authorization headers only).
- No usage estimate was needed: all seven providers reported
  top-level token counts.
- `nemotron-3.5-lightning` tripped `sanity_check_usage` exactly as
  designed (8 output tokens, empty reply — hidden reasoning); the
  note is recorded here per the T15 contract.
- gemma on nvidia was slow (71 s, well under the 110 s read
  timeout — keep an eye on it for T18 budgeting).
- Cohere `north-mini-code:free` and `mistral-small` are absent from
  this run: the planned OpenRouter id is not in the live catalog
  (nearest: cohere/command-a family) and no usable MISTRAL key is
  set. No substitutions invented; revisit when the owner updates
  the catalog or adds the key.

### 2026-11-20 — gemma free backup + per-model ordering

Owner decisions: per-model provider order in `models.json` is now
the contract (first listed = primary, rest = fallbacks; pinned by
`test_model_entry_order_sets_primary_and_backup`), and
`gemma-4-31b-it` gained `openrouter (google/gemma-4-31b-it:free)`
as its SECOND provider — nvidia stays primary. Verification of the
two new `:free` aliases (tiny calls, same recipe) hit the shared
quota pool:

| canonical | provider (alias) | in/out tokens | est. | finish | latency | sanity |
|---|---|---|---|---|---|---|
| particle-1 | openrouter (particle-ai/particle-1:free) | — | — | — | — | FAILED: HTTP 429 "Provider returned error" (free pool) — NOT added to models.json pending owner re-verification |
| gemma-4-31b-it | openrouter (google/gemma-4-31b-it:free) | — | — | — | — | FAILED: HTTP 429 "Provider returned error" (free pool) — backup added anyway per owner decision |

Caveat: OpenRouter's `:free` models share one daily quota pool per
key, so `gemma-4-31b-it:free` is backup-only and `nemotron-3.5-lightning:free`
(and a future `particle-1:free`) draw from that same daily quota —
a dry pool takes all of them down together, which is exactly why
the free variant must never be the primary path. The gemma `:free`
id itself is live-catalog-verified (it appears in OpenRouter's
`:free` listing); the earlier nvidia primary call succeeded (71 s).
Re-run the two tiny calls when the pool reopens to complete the
verification rows.

### 2026-11-20 — free-tier-only correction (subject §V.6.1)

The subject mandates exclusively free-tier models (no paid plans,
credits, or billing-enabled accounts). The two paid canonicals were
removed from `models.json`: qwen3-235b → replaced by
`gpt-oss-120b`@groq (owner-approved; live Groq catalog verified);
deepseek-v3 → removal only, `particle-1`@openrouter:free is the
intended replacement but its verification 429'd twice on the shared
free pool, so the slot stays empty (no substitution invented).

Verification of the new primary path (tiny call, same recipe):

| canonical | provider (alias) | in/out tokens | est. | finish | latency | sanity |
|---|---|---|---|---|---|---|
| gpt-oss-120b | groq (openai/gpt-oss-120b) | 76/8 | no | length | 0.15 s | DIVERGENCE: 8 tokens reported, empty visible text (hidden reasoning at max_tokens=8) |
| particle-1 | openrouter (particle-ai/particle-1:free) | — | — | — | — | FAILED: HTTP 429 "Provider returned error" (second consecutive day; slot held open) |

Compliance notes: the roster is now exclusively free-tier — groq
(gpt-oss-120b, qwen3.8-27b: 30 RPM / 1K RPD / 8K TPM / 200K TPD per
model on the free plan), google (gemini flash tiers, free tier
exists), openrouter `:free` entries only (nemotron primary, gemma
backup — one shared daily pool across them and a future particle-1).
nvidia stays gemma primary by owner decision, with the known
signup-credit caveat (NVIDIA NIM onboarding credits — not a paid
plan) and the 71 s cold latency observed earlier. The remaining
open item is the particle-1 slot: retry the tiny call when the
OpenRouter daily pool resets and add the canonical only on success.

## 2026-12-21 — T17 system prompt size estimate

MBPP head: 1041 characters (cap 1200). Full MBPP system prompt (head
plus the rendered manual with the real `run_tests` tool): 424
est-tokens. Cumulative input of a 3-step run (prompt + task + two
reply/observation rounds at 1200/700/2100 characters): 4272
est-tokens against the 6000-token input budget. These are
characters-divided-by-four estimates only; real usage is recorded by
the bench harness.

After the T14 review fixes the manual renders parameter types, so
the prompt grew: full MBPP system prompt 443 est-tokens; three-step
cumulative input 4329 est-tokens (90 % guard 5400, hard cap 6000);
a fourth request (prompt + task + three history rounds) costs 2843
est-tokens against 1671 remaining — it does not fit, by design; the
loop's budget guard owns that boundary. Characters-divided-by-four
estimates only; real usage is recorded by the harness at T20.

## 2026-12-24 — Worker memory limit and the host locale

Under a UTF-8 locale glibc maps the whole `/usr/lib/locale/locale-archive`
into every process at startup, and the Worker applies `RLIMIT_AS` after
that mapping exists. Measured on the development host (archive
233,385,008 bytes): the Worker's address space after its imports is
268,384 kB with `LANG=en_US.UTF-8` and 40,372 kB with `LC_ALL=C`. At
`max_memory_mb: 256` the Worker therefore started above its own limit
and the next allocation failed with `MemoryError`; the two memory-limit
tests failed in 4 of 5 runs under the UTF-8 locale and passed in 5 of 5
under `LC_ALL=C`. At the default 512 about 223 MiB of the limit went to
locale data.

`SandboxProcess.start()` now starts the Worker with `LC_ALL=C` and
`PYTHONUTF8=1`: no archive mapping, text encodings still UTF-8. How the
limit is applied is unchanged. On hosts whose locale archive is small
the old behaviour passed the tests, which is why this stayed hidden.

## 2026-12-23 — T19 first real run

First real API runs of `python -m agent_mbpp`: task mbpp_11 with
gemini-3.5-flash-lite via the OpenAI-compatible Google endpoint.
Limits off (mbpp limits x10): PASSED at the grader — 2 iterations,
2 requests, 1453 input / 205 output tokens, 12.7 s. Limits on (the
repo models.json): also PASSED — 2 iterations, 2 requests, 1425
input / 177 output tokens, 11.4 s. Both artifacts validate mbpp_11
correctness, and metrics sit far inside the 10 / 6000 / 1500 / 120
caps.

Raw usage objects from Google carry only completion_tokens,
prompt_tokens and total_tokens — no reasoning field at all (no
completion_tokens_details), so nothing is reported either inside or
outside completion_tokens. The client rule "count reasoning
separately only when it is not already included in completion"
therefore reduces to taking completion_tokens as-is, and the
per-step output_tokens match the raw values exactly (186 and 19
with limits off, 158 and 19 with limits on); the totals equal the
per-step sums.

The fresh-sandbox final validator accepted the first final answer
in both runs — no veto, no re-ask. Each run ended at step 2 with
success true and error null; step 1 had already shown the public
tests passing ({"success": true}) in the loop sandbox.

## 2026-12-24 — T20 official test measurement

The official test-split measurement of the MBPP harness, both arms
measured once on commit 50dd17e with a clean tree, LC_ALL=C,
`--seeds 101 102 --n-tasks 20` (38 distinct tasks),
`--model gemini-3.5-flash-lite --pause 5 --provider-cooldown 60`:
`official-sandbox` with the sandbox final check and `official-mcp`
with the MCP final check, 40 task runs each on the `test` split.
Sandbox arm: 37/40 pass (92.5%, 95% CI 0.801–0.974), wall median
7.8 s / p95 19.3 s / max 37.4 s, median 1482 input / 187 output
tokens, 95 requests, 0 retries. MCP arm: 38/40 pass (95.0%, 95% CI
0.835–0.986), wall median 9.0 s / p95 25.8 s / max 56.2 s, median
1537 input / 204 output tokens, 102 requests, 0 retries. Logic,
latency, crash, provider and infra outcomes stayed at zero in both
arms.

Every non-passing run ended on a budget limit. In the sandbox arm:
task 461 (seed 101) hit "Budget exhausted: input token budget
reached", task 124 (seed 102) hit "Budget exceeded: hard input
tokens limit", and task 438 (seed 102) hit "Budget exhausted:
output token budget reached". In the MCP arm both non-passing runs,
tasks 124 and 438 (seed 102), hit "Budget exceeded: hard input
tokens limit".

The paired comparison: model and split identical, all 40 runs pair
by seed and task, no unmatched or duplicate keys; both pass 37,
sandbox-only 0, MCP-only 1 (task 461, seed 101), neither 2 (tasks
124 and 438, seed 102). Median input tokens 1482 vs 1537, median
requests 2 vs 2, median wall 7.8 s vs 9.0 s, median final-check
duration 174.0 ms vs 42.0 ms. Both arms meet the T20 targets: pass
rate >= 80% within the task limits and wall p95 <= 100 s.

Budget ledger: 33 task runs used before the measurement, 113 of 120
after; the two arms made 197 model requests against the 500/day
limit.

Before the run, a direct probe checked how the model reports
thinking tokens with the default request (7 requests, none a task
run). The native API returned no `thoughtsTokenCount` on three
prompts, and `completion_tokens` equalled the native
`candidatesTokenCount` each time, so `output_tokens` is the
complete output count for this model.

## 2026-12-28 — First real SWE-bench runs and model probes

First real SWE-bench runs: harness at `f56cea2`, local mode
(`--no-docker`), one instance per run, every run validated by the
grader in the evaluation images (dataset SWE-bench_Verified). The
runs are recorded in `benchmarks/swebench_devlog.md`.

T24 hard gate PASSED: `django__django-11066`,
`gemini-3.5-flash-lite` — 9 of 30 iterations, 29,445 input tokens,
302 output tokens, 61.6 s.

Pool with `gemini-3.5-flash-lite`:

| instance | outcome | iterations | time |
|---|---|---|---|
| sympy__sympy-13480 | pass | 18 | 129 s |
| sympy__sympy-18189 | pass | 7 | 84 s |
| pydata__xarray-4629 | pass | 7 | 45 s |

All three and the Django gate instance pass again on a second run.
`sympy__sympy-14711` hits the iteration limit in both tune runs (30
iterations each). Its image runs Python 3.9 and the checkout does not
import on 3.10; tune-1's sandbox ran 3.10, and the model still called
`edit_file` four times, so a partial patch was rescued from the
testbed after the budget ran out. On tune-2 the sandbox ran 3.9 like
the image, but the model never called `edit_file`: 8 of 30 steps put
something other than a tool call into the sandbox, five of them bare
function definitions, so no patch existed.
`scikit-learn__scikit-learn-13439` was not run in local mode
(compiled extensions).

Model probes on `pydata__xarray-4629`: `nemotron-3.5-lightning`
(OpenRouter `:free`) PASS in 6 requests; `qwen3.8-27b` (Groq) HTTP
429 at 5,722 of 7,000 input tokens per minute on one key after three
steps; `gpt-oss-120b` (Groq) HTTP 400 "Tool choice is none, but
model called a tool" at the first request.

One tiny call per model with `stop` (2026-12-28 23:45 and
2026-12-30 00:26 CET). Answered with a code block:

| provider | alias | latency |
|---|---|---|
| Google | gemini-3.1-flash-lite | 3.2 s; 0.6 s on the second key |
| NVIDIA | nemotron-3.5-lightning-30b-a3b | 0.9 s |
| NVIDIA | nemotron-3-nano-omni-30b-a3b-reasoning | 1.1 s |
| NVIDIA | qwen4-35b-a3b | 34 s first call; 0.8 s later |
| OpenRouter | nemotron-3-ultra-550b-a55b:free | 0.6 s |
| Groq | gpt-oss-20b | 0.2 s |
| Groq | qwen3.8-27b | 0.1 s |

Not ready: OpenRouter `glm-5.3:free` and `intellect-4:free` (429),
`flint-v1.1:free` (reasoning first, no answer at a small budget);
Google `gemma-4-26b-a4b-it` (emits `<thought>` text and reports 0
completion tokens), `gemma-4-31b-it` (timeout), `gemini-3.8-flash`
(503), `gemini-3.6-flash` (thinks first: 47 s); NVIDIA
`kimi-k3.1-pro` (timeout), `glm-5.3-flash` (51 s).

Retired or not enabled: NVIDIA `google/gemma-4-31b-it` (HTTP 410,
end of life 2026-11-24); Google `gemini-2.5-flash-lite` (404);
NVIDIA `nemotron-3-ultra-550b-a55b` and `google/gemma-3-12b-it`
(404, not for this account).

Keys by name only: `GOOGLE_API_KEY`, `GOOGLE_API_KEY_2`,
`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY` answer;
`GROQ_API_KEY_2`, `OPENROUTER_API_KEY_2` and `MISTRAL_API_KEY` are
empty. The OpenRouter account has purchased credits before (1,000
free requests a day); it is used for testing only, and evaluation
uses never-funded accounts (50 a day each).

Free limits read live: Groq 10 requests a minute, 100 a day, 8,000
tokens a minute, 200,000 a day per model; OpenRouter free variants
20 a minute, 50 a day (1,000 with 10 or more credits bought);
Google per project, shown only in AI Studio. Mistral's API has had
no free usage since November 2026; GitHub Models was retired on
2026-07-30.

## 2027-01-02 — T24 hard gate in Docker mode

The T24 hard gate now passes in Docker mode: run
`gate-3-docker/debug-0/gemini-3.5-flash-lite/django__django-11066` on
the merged tree `8cdf8d6` — this branch with `main` merged in, so T22
`docker_env.py` and the T23 Docker-mode tools are in (both merged
2027-01-01 as PRs #32 and #34) — `--docker`, model
`gemini-3.5-flash-lite`, image
`swebench/sweb.eval.x86_64.django_1776_django-11066` already cached.
The agent passed in 11 of 30 iterations and 11 requests: 37,209
input / 415 output tokens, 54.3 s agent / 55.5 s wall, exit 0, no
timeout. Plain agent submission (no rescue), no honesty-screen hits,
`grader_correctness` true; `moulinette_eval validate swebench` →
PASSED. The patch is the one-line fix
`content_type.save(using=db, update_fields={'model'})` in
`django/contrib/contenttypes/management/__init__.py`. Docker events
during the run: one container created, started and destroyed, 31
`docker exec` calls, no `agent-smith=1` container left afterwards.
The run is recorded in `benchmarks/swebench_devlog.md`.

## 2027-01-02 — T25 tuning in Docker mode

The T25 tuning runs went through in Docker mode on tree `7e83fa4`
(= `main`, which carries T22 `docker_env.py` and the T23 Docker-mode
tools): `--docker`, model `gemini-3.5-flash-lite`, clean tree, images
cached, every run graded with `moulinette_eval validate swebench`.
Docker mode is the evaluation mode. Acceptance for the pool is ≥4/6
within limits, reproducible on a re-draw: draw 1 passes 6/6, the
re-draw passes 5/6. Four hold-outs were recorded with their real
outcomes, two of them pass. The runs are recorded in
`benchmarks/swebench_devlog.md` under the labels `tune-3-docker`
(pool-0, seed 0), `tune-4-docker` (pool-1, seed 1) and
`holdout-1-docker` (holdout-0, seed 0).

Pool, draw 1 vs draw 2 (outcome, iterations, wall):

| instance | draw 1 | draw 2 |
|---|---|---|
| django__django-11066 | pass, 9 it, 48.7 s | pass, 7 it, 32.5 s |
| pydata__xarray-4629 | pass, 7 it, 33.2 s | pass, 10 it, 46.8 s |
| scikit-learn__scikit-learn-13439 | pass, 19 it, 154.5 s | pass, 22 it, 102.3 s |
| sympy__sympy-13480 | pass, 9 it, 54.6 s | pass, 11 it, 49.9 s |
| sympy__sympy-14711 | pass, 27 it, 200.5 s | budget, 30/30 it, 151.8 s |
| sympy__sympy-18189 | pass, 10 it, 65.2 s | pass, 11 it, 95.2 s |

Draw 1 totals 283,326 input / 2,627 output tokens and 557 s, all six
submissions plain agent, no retries, honesty screen clean. It is the
first Docker-mode run of `scikit-learn__scikit-learn-13439`, which
compiled extensions had kept out of local mode. `sympy__sympy-14711`,
open in local mode since 2026-12-28, passes in Docker mode because the
sandbox runs the image's Python 3.9 and the checkout imports. On the
re-draw the same instance hits the iteration limit without a single
`edit_file` call: bare code went into the sandbox at steps 20, 25 and
29, steps 15–16 were empty turns, and 8 of the `run_command` steps
include the test-runner hunt — no patch existed, submission `none`.

Hold-outs (outcome, iterations, wall, submission):

| instance | outcome | iterations | wall | submission |
|---|---|---|---|---|
| django__django-14493 | pass | 30/30 | 144.6 s | rescue |
| scikit-learn__scikit-learn-14141 | pass | 27/30 | 143.1 s | agent |
| django__django-14315 | budget | 30/30 | 143.5 s | rescue |
| psf__requests-1766 | logic | 22 | 137.9 s | agent |

`django__django-14493` passes through the rescue: the budget ran out
and the rescued partial patch passed the grader.
`django__django-14315` ends in budget with 17 `read_file` calls, and
its rescued partial patch (561 characters) fails the grader.
`psf__requests-1766` submits a plain patch the grader rejects (logic).

Hand metrics on the draw-1 traces: `run_tests()` is used in 0/6
traces; `run_command` steps spent finding a test runner: 3, 2, 6, 0,
6, 4 (21 total); empty turns: 1, 0, 4, 0, 3, 1; first read → first
edit of the patched file: 3→7, 2→5, 6→16, 2→5, 5→23, 2→7;
iterations between the first green test run after the edit and
`final_answer`: 1, 1, 2, 2, 3, 2 — the plan's 0–1 target is met in
2 of 6, the extra steps being a standalone `get_patch` and one more
check.

Failure categories seen: exploration waste (empty turns, the
test-runner hunt, `django__django-14315`); budget overrun with bare
code instead of `edit_file` (`sympy__sympy-14711`, draw 2); logic
(`psf__requests-1766`).

Budget ledger after these runs: 56/120 runs; phase tune 25/35, gate
3/5, matrix 28/45. The prompt is unchanged — it is the final prompt;
the levers (steer to `run_tests()`, no bare code) are documented
follow-ups, not applied.
