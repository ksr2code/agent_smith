"""Frozen observation strings recorded in every step trace."""

OBSERVATION_PREFIX = "Observation:\n"
NO_BLOCK = (
    "No code block was found in your reply. Reply again with a Thought"
    " line and exactly ONE python code block, and no text after the"
    " block."
)
MALFORMED_NOTE = (
    "Note: your last code block was malformed and was interpreted"
    " anyway ({explanation}). Check that it ran as you intended."
)
TIMEOUT_NOTE = (
    "The step hit the execution time limit; the output above is partial"
    " and your variables were reset. Define anything you need again."
)
TRUNCATED_NOTE = "[output truncated: {dropped} more characters were not shown]"
STRATEGY_NUDGE = (
    "You repeated the same code as the previous step, so the result is"
    " the same. Change your approach instead of resubmitting it."
)
FINAL_CHECK_FAILED = (
    "Your final answer was rejected by the final check: it did not pass"
    " the task's public tests. Fix the code and submit it again with"
    " final_answer(code)."
)
FINAL_CHECK_UNAVAILABLE = (
    "The final check could not run ({error}), so your answer has not"
    " been checked. Submit the same code again with final_answer(code)."
)
BLANK_ANSWER_NOTE = (
    "Your final answer was empty. Submit the solution itself with"
    " final_answer(code), or final_answer(get_patch()) for SWE-bench."
)
SYNTAX_ERROR_NOTE = (
    "Your code raised a syntax error:\n{error}\nFix it and send the"
    " complete corrected block."
)
ERROR_MARK = "[ERROR]"
UNKNOWN_ERROR = "the sandbox reported an error without details"
EMPTY_OUTPUT = "(completed with no output)"
