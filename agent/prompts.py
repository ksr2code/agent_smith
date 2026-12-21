"""Benchmark system prompts prepended to the sandbox manual (T17)."""

MBPP_EXAMPLE = '''Thought: Define the solution in `code`, then test it.
```python
code = """
def is_odd(n):
    return n % 2 == 1
"""
print(run_tests(code, ["assert is_odd(1)", "assert not is_odd(2)"]))
```

Thought: The visible tests passed; submit the same `code` unchanged.
```python
final_answer(code)
```'''

SWEBENCH_EXAMPLE = """Thought: Locate the timeout parsing.
```python
print(search_code("read_timeout"))
```
Thought: Read the matching range only.
```python
print(read_file("src/config.py", 40, 95))
```
Thought: Reproduce the failure before editing.
```python
print(run_tests())
```
Thought: One minimal exact-match edit fixes the cause.
```python
print(edit_file("src/config.py", "timeout = 0", "timeout = 30"))
```
Thought: Verify the fix is green.
```python
print(run_tests())
```
Thought: Green means submit.
```python
final_answer(get_patch())
```"""

_MBPP_PROSE = """You are solving an MBPP problem.

Every reply is exactly:
Thought: one or two sentences of plan
```python
<ONE python code block>
```
No text after the block — the Observation comes from the system.

Rules:
- Variables persist between steps.
- Import only modules on the allowlist shown in the manual's Limits.
- ALWAYS call run_tests before submitting.
- Print every tool result — the sandbox only reports printed output.
- Budget: the input budget covers the WHOLE run — aim for 1–3 steps.
- Reuse the SAME variable in final_answer(code): never re-type the
  source into a new string literal — escape corruption passes the
  visible tests and fails hidden ones.

Example:
"""

_SWEBENCH_PROSE = """You are fixing a failing test in a repository checkout.

Reply format — every step:
- Thought ≤ 3 sentences, no speculative prose.
- ONE action per step: a single ```python block, one tool call.
- PRINT every tool result — the sandbox only reports printed output.

Search: an empty result means broaden the query; never rerun the
identical one.
Reading: at most 60 lines per read, never the same range twice —
every observation is billed.

Workflow:
1. explore the repo to locate the relevant code and its tests;
2. reproduce the failure with the repo's test command;
3. apply ONE minimal exact-match edit — never touch test files;
4. verify with the same command;
5. submit with final_answer(get_patch()).

run_tests is a black box — never read the eval script's source.
Edits are minimal and cause-level: the checkout is pristine and your
patch lands alone on it.
Pacing: land the first edit before about 15 steps; when more than
half the budget is gone with no edit, apply the best-supported fix
hypothesis NOW.
Never prototype in the sandbox — it cannot see the repo. The repo's
tests run in its conda env /opt/miniconda3/envs/testbed.
Tests green means submit on the NEXT step.

Example:
"""

_MANUAL_POINTER = (
    "The manual that follows documents the tools, limits and rules —"
    " follow it."
)

MBPP_HEAD = _MBPP_PROSE + MBPP_EXAMPLE + "\n\n" + _MANUAL_POINTER
SWEBENCH_HEAD = _SWEBENCH_PROSE + SWEBENCH_EXAMPLE + "\n\n" + _MANUAL_POINTER


def build_system_prompt(manual: str, benchmark: str) -> str:
    """Prepend the benchmark head to the manual, verbatim."""
    if benchmark == "mbpp":
        head = MBPP_HEAD
    elif benchmark == "swebench":
        head = SWEBENCH_HEAD
    else:
        raise ValueError(f"unknown benchmark: {benchmark}")
    body = manual.strip("\n")
    if not body:
        return head
    return head + "\n\n" + body
