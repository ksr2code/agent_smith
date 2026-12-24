"""The plain MBPP task prompt: the task's own text and nothing else.

No examples, no hints, nothing from the hidden test — the system
prompt (agent/prompts.py) carries the strategy; this prompt carries
only the four labelled facts of the task plus the submission line.
"""

from models import MBPPTaskInput

_DEFINITION = "Task definition:"
_SIGNATURE = "Function signature:"
_PUBLIC_TESTS = "Public tests:"
_IMPORTS = "Imports:"
_CLOSING = (
    "When the public tests pass, submit the function code with "
    "final_answer(code)."
)


def build_mbpp_task_prompt(task: MBPPTaskInput) -> str:
    """Render the four labelled sections and the closing line."""
    sections = [
        _DEFINITION + "\n" + task.task_definition,
        _SIGNATURE + "\n" + task.function_definition,
        _PUBLIC_TESTS + "\n" + "\n".join(task.test_list),
        _IMPORTS + "\n" + "\n".join(task.test_imports),
    ]
    return "\n\n".join(sections) + "\n\n" + _CLOSING
