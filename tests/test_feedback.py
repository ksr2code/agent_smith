"""Tests for the frozen observation strings (T18)."""

import pytest

from agent import feedback

EXPECTED = {
    "OBSERVATION_PREFIX": "Observation:\n",
    "NO_BLOCK": (
        "No code block was found in your reply. Reply again with a"
        " Thought line and exactly ONE python code block, and no text"
        " after the block."
    ),
    "MALFORMED_NOTE": (
        "Note: your last code block was malformed and was interpreted"
        " anyway ({explanation}). Check that it ran as you intended."
    ),
    "TIMEOUT_NOTE": (
        "The step hit the execution time limit; the output above is"
        " partial and your variables were reset. Define anything you"
        " need again."
    ),
    "TRUNCATED_NOTE": (
        "[output truncated: {dropped} more characters were not shown]"
    ),
    "STRATEGY_NUDGE": (
        "You repeated the same code as the previous step, so the result"
        " is the same. Change your approach instead of resubmitting it."
    ),
    "FINAL_CHECK_FAILED": (
        "Your final answer was rejected by the final check: it did not"
        " pass the task's public tests. Fix the code and submit it"
        " again with final_answer(code)."
    ),
    "FINAL_CHECK_UNAVAILABLE": (
        "The final check could not run ({error}), so your answer has"
        " not been checked. Submit the same code again with"
        " final_answer(code)."
    ),
    "BLANK_ANSWER_NOTE": (
        "Your final answer was empty. Submit the solution itself with"
        " final_answer(code), or final_answer(get_patch()) for SWE-bench."
    ),
    "SYNTAX_ERROR_NOTE": (
        "Your code raised a syntax error:\n{error}\nFix it and send the"
        " complete corrected block."
    ),
    "ERROR_MARK": "[ERROR]",
    "UNKNOWN_ERROR": "the sandbox reported an error without details",
    "EMPTY_OUTPUT": "(completed with no output)",
}


@pytest.mark.parametrize(
    "name",
    [
        "OBSERVATION_PREFIX",
        "NO_BLOCK",
        "MALFORMED_NOTE",
        "TIMEOUT_NOTE",
        "TRUNCATED_NOTE",
        "STRATEGY_NUDGE",
        "FINAL_CHECK_FAILED",
        "FINAL_CHECK_UNAVAILABLE",
        "BLANK_ANSWER_NOTE",
        "SYNTAX_ERROR_NOTE",
        "ERROR_MARK",
        "UNKNOWN_ERROR",
        "EMPTY_OUTPUT",
    ],
)
def test_feedback_runtime_bytes(name: str) -> None:
    # Catches: any reworded or re-punctuated graded observation string.
    assert isinstance(getattr(feedback, name), str)
    assert getattr(feedback, name) == EXPECTED[name]


def test_templates_format_with_arbitrary_values() -> None:
    # Catches: templates broken by braces or newlines in the values.
    explanation = "unclosed {brace} and\na newline"
    dropped = "123456 {not_a_field}\n"
    error = "SyntaxError: invalid syntax {x}\nline two"
    note = feedback.MALFORMED_NOTE.format(explanation=explanation)
    shown = feedback.TRUNCATED_NOTE.format(dropped=dropped)
    fixed = feedback.SYNTAX_ERROR_NOTE.format(error=error)
    assert isinstance(note, str) and explanation in note
    assert isinstance(shown, str) and dropped in shown
    assert isinstance(fixed, str) and error in fixed
