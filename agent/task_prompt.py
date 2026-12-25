"""The plain task prompts: the task's own text and nothing else.

No strategy text, no examples — the system prompt (agent/prompts.py)
carries that: MBPP_HEAD over the MBPP prompt, SWEBENCH_HEAD over the
SWE-bench one. The MBPP prompt is the four labelled facts of the task
plus the submission line; the SWE-bench prompt is the instance, the
repo, the problem statement and the hints.
"""

from models import MBPPTaskInput, SWEBenchTaskInput

_DEFINITION = "Task definition:"
_SIGNATURE = "Function signature:"
_PUBLIC_TESTS = "Public tests:"
_IMPORTS = "Imports:"
_CLOSING = (
    "When the public tests pass, submit the function code with "
    "final_answer(code)."
)

_INSTANCE = "Instance:"
_REPOSITORY = "Repository:"
_PROBLEM = "Problem statement:"
_HINTS = "Hints:"


def build_mbpp_task_prompt(task: MBPPTaskInput) -> str:
    """Render the four labelled sections and the closing line."""
    sections = [
        _DEFINITION + "\n" + task.task_definition,
        _SIGNATURE + "\n" + task.function_definition,
        _PUBLIC_TESTS + "\n" + "\n".join(task.test_list),
        _IMPORTS + "\n" + "\n".join(task.test_imports),
    ]
    return "\n\n".join(sections) + "\n\n" + _CLOSING


def build_swebench_task_prompt(task: SWEBenchTaskInput) -> str:
    """Render the instance, repo, problem statement and hints."""
    sections = [
        _INSTANCE + "\n" + task.instance_id,
        _REPOSITORY + "\n" + task.repo,
        _PROBLEM + "\n" + task.problem_statement,
    ]
    if task.hints_text:
        sections.append(_HINTS + "\n" + task.hints_text)
    return "\n\n".join(sections)
