"""Tests for the agent loop (T18)."""

import time
from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest

from agent import feedback
from agent.extract import extract_code
from agent.final_check import FinalCheckDeadlineExceeded, FinalCheckUnavailable
from agent.loop import AgentLoop
from agent.prompts import build_system_prompt
from llm.client import LLMError, LLMResponse
from models import SolutionOutput

LIMITS = {
    "max_iterations": 10,
    "max_input_tokens": 6000,
    "max_output_tokens": 1500,
    "max_time_seconds": 120.0,
}
MANUAL = "# Sandbox manual\n\n## Tools\n- `add(a, b)` — Add two integers."


@dataclass(frozen=True)
class _Result:
    """Scripted sandbox outcome for one execute call."""

    status: str
    stdout: str = ""
    error: str | None = None
    final_answer: str | None = None


class _Sandbox:
    """Scripted sandbox: pops results, records (code, task_deadline)."""

    def __init__(self, results: list[object]) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, float]] = []

    def execute(self, code: str, *, task_deadline: float) -> object:
        self.calls.append((code, task_deadline))
        item = self.results.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _LLM:
    """Scripted model: pops responses, records the call arguments."""

    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        messages: object,
        model: str,
        stop: object = None,
        max_tokens: object = None,
        *,
        deadline: object = None,
    ) -> object:
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
                "stop": stop,
                "max_tokens": max_tokens,
                "deadline": deadline,
            }
        )
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _Clock:
    """Settable clock standing in for ``time.monotonic``."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _AfterCallClock:
    """Clock that jumps ahead once the model has been called."""

    def __init__(self, llm: _LLM, start: float) -> None:
        self._llm = llm
        self._start = start

    def __call__(self) -> float:
        if self._llm.calls:
            return self._start + 200.0
        return self._start


class _Validator:
    """Scripted final check popping the scripted verdicts."""

    def __init__(self, verdicts: list[bool]) -> None:
        self.verdicts = list(verdicts)
        self.received: list[str] = []

    def __call__(self, solution: str) -> bool:
        self.received.append(solution)
        return self.verdicts.pop(0)


class _ScriptedValidator:
    """Scripted final check: exceptions in the list are raised."""

    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.received: list[str] = []

    def __call__(self, solution: str) -> bool:
        self.received.append(solution)
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return bool(item)


def _response(
    text: str,
    *,
    input_tokens: int = 100,
    output_tokens: int = 20,
    retries: int = 0,
) -> LLMResponse:
    return LLMResponse(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        request_time_ms=5.0,
        retries=retries,
        api_url="https://api.example.com/v1",
        model_name="test-model",
        finish_reason="stop",
        usage_raw={},
    )


def _reply_text(code: str) -> str:
    return "Thought: I will compute the answer.\n```python\n" + code + "\n```"


def _reply(code: str) -> LLMResponse:
    return _response(_reply_text(code))


def _run(llm: _LLM, sbx: _Sandbox, **overrides: object) -> SolutionOutput:
    loop = AgentLoop(
        llm,
        sbx,
        MANUAL,
        overrides.get("limits") or LIMITS,
        "test-model",
        overrides.get("final_validator"),
        observation_cap=overrides.get("observation_cap", 2000),
        clock=overrides.get("clock") or time.monotonic,
    )
    return loop.run("Solve it.", "mbpp", 7)


def test_one_step_final_answer_is_captured() -> None:
    # Catches: a final answer lost or mis-shaped on the happy path.
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="def f(): return 1")])
    out = _run(llm, sbx)
    assert out.success is True
    assert out.solution == "def f(): return 1"
    assert out.error is None
    assert out.iterations == 1
    assert out.steps[0].sandbox_input == "final_answer(code)"
    assert out.total_requests == 1


def test_no_block_feeds_back_without_a_sandbox_call() -> None:
    # Catches: a sandbox call or lost feedback on a blockless reply.
    llm = _LLM(
        [
            _response(
                "I will think about the problem first.", input_tokens=111
            ),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox([_Result("final", final_answer="done")])
    out = _run(llm, sbx)
    assert len(sbx.calls) == 1
    assert llm.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "Observation:\n" + feedback.NO_BLOCK,
    }
    assert out.steps[0].sandbox_input == ""
    assert out.steps[0].input_tokens == 111


def test_identical_code_gets_the_strategy_nudge() -> None:
    # Catches: a resubmitted identical script going unnoticed.
    llm = _LLM(
        [
            _reply("print(1)"),
            _reply("print(1)"),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="1"),
            _Result("ok", stdout="1"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    message = llm.calls[2]["messages"][-1]["content"]
    assert message.endswith(feedback.STRATEGY_NUDGE)
    assert out.success is True


def test_output_budget_stops_at_ninety_percent() -> None:
    # Catches: a loop running past the output-token budget stop.
    llm = _LLM(
        [
            _response(_reply_text("print(1)"), output_tokens=700),
            _response(_reply_text("print(2)"), output_tokens=700),
            _response(_reply_text("print(3)"), output_tokens=700),
        ]
    )
    sbx = _Sandbox([_Result("ok", stdout="1"), _Result("ok", stdout="2")])
    out = _run(llm, sbx)
    assert len(llm.calls) == 2
    assert out.success is False
    assert out.solution == ""
    assert out.error is not None
    assert out.error.startswith("Budget exhausted:")


def test_hard_input_overrun_ends_the_task_with_real_totals() -> None:
    # Catches: a final call crossing the hard input limit claiming success.
    llm = _LLM(
        [
            _response(_reply_text("print(1)"), input_tokens=3000),
            _response(_reply_text("final_answer(code)"), input_tokens=3100),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="1"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    assert out.success is False
    assert out.error == "Budget exceeded: hard input tokens limit"
    assert len(out.steps) == 2
    assert out.total_input_tokens == 6100
    assert out.steps[1].sandbox_input == ""
    assert out.steps[1].sandbox_output == ""
    assert out.steps[1].llm_output == _reply_text("final_answer(code)")
    assert len(sbx.calls) == 1
    assert len(sbx.calls) == sum(1 for s in out.steps if s.sandbox_input)


def test_hard_output_overrun_ends_the_task_with_real_totals() -> None:
    # Catches: a final call crossing the hard output limit claiming success.
    llm = _LLM(
        [
            _response(_reply_text("print(1)"), output_tokens=800),
            _response(_reply_text("final_answer(code)"), output_tokens=750),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="1"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    assert out.success is False
    assert out.error == "Budget exceeded: hard output tokens limit"
    assert len(out.steps) == 2
    assert out.total_output_tokens == 1550
    assert out.steps[1].sandbox_input == ""
    assert out.steps[1].sandbox_output == ""
    assert out.steps[1].llm_output == _reply_text("final_answer(code)")
    assert len(sbx.calls) == 1
    assert len(sbx.calls) == sum(1 for s in out.steps if s.sandbox_input)


def test_final_inside_hard_limits_stays_eligible_past_the_guard() -> None:
    # Catches: a legal late final refused because of the 90% guard.
    clock = _Clock(500.0)
    llm = _LLM(
        [
            _response(_reply_text("print(1)"), input_tokens=3000),
            _response(_reply_text("final_answer(code)"), input_tokens=2500),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="1"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx, clock=clock)
    assert out.success is True
    assert out.solution == "done"
    assert out.error is None
    assert out.total_input_tokens == 5500


def test_final_check_passing_after_the_deadline_is_refused() -> None:
    # Catches: a final check accepting an answer past the task deadline.
    clock = _Clock(500.0)

    def late_validator(_answer: str) -> bool:
        clock.now = 700.0
        return True

    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="late answer")])
    out = _run(llm, sbx, final_validator=late_validator, clock=clock)
    assert out.error == "Task deadline exceeded"
    assert out.success is False
    assert out.solution == ""
    assert len(out.steps) == 1
    assert out.total_requests == 1


def test_expired_deadline_refuses_the_answer_without_validation() -> None:
    # Catches: a validator call paid for an answer past the deadline.
    clock = _Clock(500.0)

    class _RunsPastDeadline(_Sandbox):
        """Sandbox that burns the remaining time before a final verdict."""

        def execute(self, code: str, *, task_deadline: float) -> object:
            clock.now = task_deadline + 3.0
            return super().execute(code, task_deadline=task_deadline)

    validator = _Validator([])  # any call fails the test via IndexError
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _RunsPastDeadline([_Result("final", final_answer="late answer")])
    out = _run(llm, sbx, final_validator=validator, clock=clock)
    assert validator.received == []
    assert out.error == "Task deadline exceeded"
    assert out.success is False
    assert out.solution == ""
    assert len(out.steps) == 1
    assert out.steps[0].sandbox_input == "final_answer(code)"
    assert out.steps[0].sandbox_output == "[final_answer] late answer"
    assert out.total_requests == 1


def test_iteration_limit_stops_before_the_extra_call() -> None:
    # Catches: an extra model call after the iteration limit.
    llm = _LLM([_reply("print(1)"), _reply("print(2)")])
    sbx = _Sandbox([_Result("ok", stdout="1"), _Result("ok", stdout="2")])
    out = _run(llm, sbx, limits=dict(LIMITS, max_iterations=2))
    assert len(llm.calls) == 2
    assert out.error is not None
    assert out.error.startswith("Budget exhausted: iteration")


def test_per_step_timeout_reports_partial_output_and_reset() -> None:
    # Catches: a timeout hiding partial output or skipping the reset note.
    clock = _Clock(1000.0)
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [
            _Result("timeout", stdout="partial"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx, clock=clock)
    message = llm.calls[1]["messages"][-1]["content"]
    assert "partial" in message
    assert feedback.TIMEOUT_NOTE in message
    assert "variables were reset" in message
    assert len(llm.calls) == 2
    assert out.error is None


def test_task_deadline_timeout_ends_the_task() -> None:
    # Catches: a deadline crossed during execution not ending the task.
    clock = _Clock(500.0)

    class _RunsPastDeadline(_Sandbox):
        """Sandbox whose run burns the time left before timing out."""

        def execute(self, code: str, *, task_deadline: float) -> object:
            clock.now = task_deadline + 10.0
            return super().execute(code, task_deadline=task_deadline)

    llm = _LLM([_reply("print(1)")])
    sbx = _RunsPastDeadline([_Result("timeout", stdout="partial")])
    out = _run(llm, sbx, clock=clock)
    assert len(sbx.calls) == 1
    assert len(llm.calls) == 1
    assert out.success is False
    assert out.error == "Task deadline exceeded"
    assert out.steps[0].sandbox_output == "partial\n" + feedback.TIMEOUT_NOTE


def test_deadline_passing_during_the_llm_call_skips_execute() -> None:
    # Catches: an expired deadline still reaching the sandbox execute.
    llm = _LLM([_reply("print(1)")])
    sbx = _Sandbox([_Result("ok", stdout="1")])
    clock = _AfterCallClock(llm, 500.0)
    out = _run(llm, sbx, clock=clock)
    assert sbx.calls == []
    assert out.error == "Task deadline exceeded"
    assert out.success is False
    assert len(out.steps) == 1
    assert out.steps[0].sandbox_input == ""
    assert out.steps[0].sandbox_output == ""
    assert out.steps[0].llm_output == _reply_text("print(1)")
    assert len(sbx.calls) == sum(1 for s in out.steps if s.sandbox_input)
    assert out.total_requests == 1
    assert out.total_input_tokens == 100
    assert out.total_output_tokens == 20


def test_final_check_rejection_continues_then_recovers() -> None:
    # Catches: a rejected answer accepted, or the loop dying on rejection.
    validator = _Validator([False, True])
    llm = _LLM(
        [
            _reply("final_answer(first)"),
            _reply("final_answer(second)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("final", final_answer="first try"),
            _Result("final", final_answer="second try"),
        ]
    )
    out = _run(llm, sbx, final_validator=validator)
    assert out.success is True
    assert out.solution == "second try"
    assert validator.received == ["first try", "second try"]
    assert llm.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "Observation:\n" + feedback.FINAL_CHECK_FAILED,
    }


def test_unavailable_check_asks_again_and_a_later_ok_is_accepted() -> None:
    # Catches: a check plumbing failure misread as a verdict — the
    # model must be asked again and acceptance still needs a real ok.
    validator = _ScriptedValidator(
        [FinalCheckUnavailable("worker did not start"), True]
    )
    llm = _LLM(
        [
            _response(_reply_text("final_answer(code)"), retries=3),
            _response(_reply_text("final_answer(code)"), retries=5),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("final", final_answer="first try"),
            _Result("final", final_answer="second try"),
        ]
    )
    out = _run(llm, sbx, final_validator=validator)
    note = feedback.FINAL_CHECK_UNAVAILABLE.format(
        error="worker did not start"
    )
    assert validator.received == ["first try", "second try"]
    assert llm.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "Observation:\n" + note,
    }
    assert "could not run" in out.steps[0].sandbox_output
    assert feedback.STRATEGY_NUDGE not in out.steps[0].sandbox_output
    assert out.steps[0].sandbox_output == note
    assert out.success is True
    assert out.solution == "second try"
    assert out.error is None
    assert out.total_requests == 10  # one + retries of BOTH steps
    assert out.total_input_tokens == 200
    assert out.total_output_tokens == 40


def test_resubmission_after_unavailable_check_is_not_nudged() -> None:
    # Catches: the strategy nudge contradicting the re-ask — the model
    # resubmits the same code exactly as the unavailable-check
    # observation tells it to, and the next step's observation must
    # not scold it for repeating.
    validator = _ScriptedValidator(
        [
            FinalCheckUnavailable("worker did not start"),
            FinalCheckUnavailable("worker did not start"),
            True,
        ]
    )
    llm = _LLM(
        [
            _reply("final_answer(code)"),
            _reply("final_answer(code)"),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("final", final_answer="the answer"),
            _Result("final", final_answer="the answer"),
            _Result("final", final_answer="the answer"),
        ]
    )
    out = _run(llm, sbx, final_validator=validator)
    note = feedback.FINAL_CHECK_UNAVAILABLE.format(
        error="worker did not start"
    )
    for index in (0, 1):
        assert "could not run" in out.steps[index].sandbox_output
        assert feedback.STRATEGY_NUDGE not in out.steps[index].sandbox_output
    assert llm.calls[2]["messages"][-1]["content"] == ("Observation:\n" + note)
    assert out.success is True
    assert out.error is None


def test_always_unavailable_check_ends_in_an_honest_budget_stop() -> None:
    # Catches: an unverified answer accepted, or the paid step lost,
    # when the check can never run.
    validator = _ScriptedValidator([FinalCheckUnavailable("down")])
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="the answer")])
    out = _run(
        llm,
        sbx,
        final_validator=validator,
        limits=dict(LIMITS, max_iterations=1),
    )
    assert out.success is False
    assert out.error == "Budget exhausted: iteration limit reached"
    assert len(out.steps) == 1
    assert out.steps[0].input_tokens == 100
    assert out.steps[0].output_tokens == 20
    assert "down" in out.steps[0].sandbox_output


def test_check_deadline_exceeded_ends_the_task() -> None:
    # Catches: the validator's own deadline raise escaping or being
    # mislabeled as a provider failure.
    validator = _ScriptedValidator([FinalCheckDeadlineExceeded("late")])
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="the answer")])
    out = _run(llm, sbx, final_validator=validator)
    assert out.success is False
    assert out.error == "Task deadline exceeded"
    assert len(out.steps) == 1
    assert out.steps[0].sandbox_output == "[final_answer] the answer"


def test_other_validator_failures_still_fail_the_loop() -> None:
    # Catches: an unexpected validator crash silently accepted.
    def broken(_answer: str) -> bool:
        raise ValueError("bad validator")

    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="the answer")])
    out = _run(llm, sbx, final_validator=broken)
    assert out.success is False
    assert out.error == "Agent loop failed: ValueError: bad validator"


def test_raising_validator_still_records_the_paid_step() -> None:
    # Catches: a validator failure discarding the response it cost.
    llm = _LLM([_response(_reply_text("final_answer(code)"), retries=2)])
    sbx = _Sandbox([_Result("final", final_answer="the answer")])

    def broken(_answer: str) -> bool:
        raise RuntimeError("broken")

    out = _run(llm, sbx, final_validator=broken)
    assert len(out.steps) == 1
    assert out.total_requests == 3
    assert out.total_input_tokens == 100
    assert out.total_output_tokens == 20
    assert out.success is False
    assert out.error == "Agent loop failed: RuntimeError: broken"
    assert out.steps[0].sandbox_input == "final_answer(code)"
    assert out.steps[0].sandbox_output == "[final_answer] the answer"


def test_blank_final_answer_gets_the_blank_answer_note() -> None:
    # Catches: an empty submission blamed on the final check.
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="  ")])
    out = _run(llm, sbx)
    assert out.success is False
    assert len(llm.calls) == 2
    assert llm.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "Observation:\n" + feedback.BLANK_ANSWER_NOTE,
    }


def test_syntax_error_gets_the_syntax_feedback() -> None:
    # Catches: a syntax error reported as a generic failure.
    llm = _LLM(
        [
            _reply("def f( return 1"),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result(
                "error", error="SyntaxError: invalid syntax (x.py, line 1)"
            ),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    expected = feedback.SYNTAX_ERROR_NOTE.format(
        error="SyntaxError: invalid syntax (x.py, line 1)"
    )
    assert llm.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "Observation:\n" + expected,
    }
    assert out.steps[0].sandbox_input == "def f( return 1"


def test_other_error_shows_stdout_then_error_mark() -> None:
    # Catches: a runtime error hiding the stdout or the error mark.
    llm = _LLM([_reply("print(x)"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [
            _Result(
                "error",
                stdout="hi",
                error="NameError: name 'x' is not defined",
            ),
            _Result("final", final_answer="done"),
        ]
    )
    _run(llm, sbx)
    assert llm.calls[1]["messages"][-1]["content"] == (
        "Observation:\nhi\n[ERROR] NameError: name 'x' is not defined"
    )


def test_error_without_details_still_shows_the_error_mark() -> None:
    # Catches: a detail-less error losing its explicit error mark.
    llm = _LLM([_reply("1 / 0"), _reply("final_answer(code)")])
    sbx = _Sandbox([_Result("error"), _Result("final", final_answer="done")])
    _run(llm, sbx)
    content = llm.calls[1]["messages"][-1]["content"]
    assert content.endswith(feedback.ERROR_MARK + " " + feedback.UNKNOWN_ERROR)


def test_unknown_status_is_reported_as_an_error() -> None:
    # Catches: an unrecognized status reported as success or silence.
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox([_Result("crashed"), _Result("final", final_answer="done")])
    _run(llm, sbx)
    content = llm.calls[1]["messages"][-1]["content"]
    assert content == (
        "Observation:\n" + feedback.ERROR_MARK + " " + feedback.UNKNOWN_ERROR
    )
    assert len(llm.calls) == 2


def test_killed_status_is_reported_as_an_error() -> None:
    # Catches: a killed run reported as success or as silence.
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox([_Result("killed"), _Result("final", final_answer="done")])
    _run(llm, sbx)
    assert "[ERROR]" in llm.calls[1]["messages"][-1]["content"]
    assert len(llm.calls) == 2


def test_killed_status_keeps_the_parent_error_line() -> None:
    # Catches: a kill error hidden under a long partial output.
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [
            _Result(
                "killed",
                stdout="x" * 2100,
                error="worker exited: variables were reset",
            ),
            _Result("final", final_answer="done"),
        ]
    )
    _run(llm, sbx)
    content = llm.calls[1]["messages"][-1]["content"]
    assert content.endswith("[ERROR] worker exited: variables were reset")


def test_long_output_keeps_the_error_line_visible() -> None:
    # Catches: long stdout cutting the error line out of the observation.
    llm = _LLM(
        [
            _reply("print('x' * 2100)\n1 / 0"),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result(
                "error",
                stdout="x" * 2100 + "\n",
                error="ZeroDivisionError: division by zero",
            ),
            _Result("final", final_answer="done"),
        ]
    )
    _run(llm, sbx)
    content = llm.calls[1]["messages"][-1]["content"]
    assert feedback.TRUNCATED_NOTE.format(dropped=101) in content
    assert content.endswith("[ERROR] ZeroDivisionError: division by zero")


def test_empty_stdout_gets_the_empty_output_note() -> None:
    # Catches: an empty stdout shown as a blank observation.
    llm = _LLM([_reply("pass"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [_Result("ok", stdout=""), _Result("final", final_answer="done")]
    )
    _run(llm, sbx)
    assert llm.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "Observation:\n" + feedback.EMPTY_OUTPUT,
    }


def test_malformed_block_runs_and_explains_the_repair() -> None:
    # Catches: a truncated block dropped instead of run and explained.
    text = "Thought: I will compute it.\n```python\nprint(1)"
    llm = _LLM([_response(text), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [_Result("ok", stdout="1"), _Result("final", final_answer="done")]
    )
    out = _run(llm, sbx)
    extracted = extract_code(text)
    assert extracted.status == "malformed"
    assert extracted.explanation is not None
    assert sbx.calls[0][0] == "print(1)"
    assert out.steps[0].sandbox_input == "print(1)"
    content = llm.calls[1]["messages"][-1]["content"]
    assert "Note: your last code block was malformed" in content
    assert extracted.explanation in content


def test_totals_come_from_the_steps() -> None:
    # Catches: totals recomputed anywhere instead of off the steps.
    llm = _LLM(
        [
            _response(
                _reply_text("print(1)"),
                input_tokens=100,
                output_tokens=10,
                retries=0,
            ),
            _response(
                _reply_text("print(2)"),
                input_tokens=200,
                output_tokens=20,
                retries=1,
            ),
            _response(
                _reply_text("final_answer(code)"),
                input_tokens=400,
                output_tokens=40,
                retries=2,
            ),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="1"),
            _Result("ok", stdout="2"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    assert out.total_requests == 6
    assert out.total_input_tokens == 700
    assert out.total_output_tokens == 70
    assert out.iterations == 3


def test_step_timestamps_are_utc_and_monotonic() -> None:
    # Catches: timestamps that drift naive or run backwards.
    llm = _LLM(
        [
            _reply("print(1)"),
            _reply("print(2)"),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="1"),
            _Result("ok", stdout="2"),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    stamps = [datetime.fromisoformat(s.timestamp) for s in out.steps]
    assert all(s.utcoffset() == timedelta(0) for s in stamps)
    assert stamps == sorted(stamps)


def test_llm_failure_becomes_a_loop_error() -> None:
    # Catches: a provider failure escaping the loop as an exception.
    llm = _LLM([LLMError("boom")])
    sbx = _Sandbox([])
    out = _run(llm, sbx)
    assert isinstance(out, SolutionOutput)
    assert out.error == "LLM generation failed: boom"
    assert out.success is False


def test_any_generate_failure_gets_the_generation_label() -> None:
    # Catches: a model client crash mislabeled as a loop failure.
    llm = _LLM([RuntimeError("down")])
    sbx = _Sandbox([])
    out = _run(llm, sbx)
    assert out.error == "LLM generation failed: down"
    assert out.success is False


def test_a_raising_clock_still_returns_a_solution() -> None:
    # Catches: a failing clock escaping the run as an exception.
    def clock() -> float:
        raise RuntimeError("clock")

    llm = _LLM([])
    sbx = _Sandbox([])
    loop = AgentLoop(llm, sbx, MANUAL, LIMITS, "test-model", clock=clock)
    out = loop.run("Solve it.", "mbpp", 7)
    assert isinstance(out, SolutionOutput)
    assert out.error is not None
    assert out.error.startswith("Agent loop failed:")
    assert out.steps == []
    assert out.total_time_seconds == 0.0


def test_final_clock_read_survives_systemexit() -> None:
    # Catches: SystemExit from the last clock read escaping the run.
    reads: list[int] = []

    def clock() -> float:
        reads.append(1)
        if len(reads) > 1:
            raise SystemExit
        return 100.0

    out = _run(_LLM([]), _Sandbox([]), clock=clock)
    assert isinstance(out, SolutionOutput)
    assert out.error == "Agent loop failed: SystemExit: "
    assert out.total_time_seconds == 0.0


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("x"),
        KeyboardInterrupt(),
        SystemExit(2),
    ],
)
def test_raising_sandbox_never_breaks_the_loop(failure: BaseException) -> None:
    # Catches: sandbox failures escaping the run, or an unrecorded step.
    llm = _LLM([_reply("print(1)")])
    sbx = _Sandbox([failure])
    out = _run(llm, sbx)
    assert isinstance(out, SolutionOutput)
    assert out.error is not None
    assert out.error.startswith("Agent loop failed:")
    assert out.error == (
        "Agent loop failed: " + type(failure).__name__ + ": " + str(failure)
    )
    assert len(llm.calls) == 1
    assert len(out.steps) == 1
    assert out.steps[0].sandbox_input == "print(1)"
    assert out.steps[0].sandbox_output == (
        "[ERROR] " + type(failure).__name__ + ": " + str(failure)
    )
    assert out.total_requests == 1
    assert out.total_input_tokens == 100
    assert out.total_output_tokens == 20


def test_raised_sandbox_note_is_truncated_to_the_cap() -> None:
    # Catches: a raise-path failure note flooding the trace past the cap.
    llm = _LLM([_reply("print(1)")])
    sbx = _Sandbox([RuntimeError("x" * 5000)])
    out = _run(llm, sbx, observation_cap=100)
    note = (
        "[ERROR] RuntimeError: "
        + "x" * 500
        + feedback.TRUNCATED_NOTE.format(dropped=4500)
    )
    cap_note = feedback.TRUNCATED_NOTE.format(dropped=len(note) - 100)
    assert out.steps[0].sandbox_output == note[:100] + cap_note
    assert len(out.steps[0].sandbox_output) <= 100 + len(cap_note)


def test_raised_error_text_is_bounded_before_the_cap() -> None:
    # Catches: a huge exception message flooding the next user message.
    llm = _LLM([_reply("print('x')")])
    sbx = _Sandbox([ValueError("y" * 10000)])
    out = _run(llm, sbx)
    note = out.steps[0].sandbox_output
    assert note == (
        feedback.ERROR_MARK
        + " ValueError: "
        + "y" * 500
        + feedback.TRUNCATED_NOTE.format(dropped=9500)
    )
    assert len(note) < 1000
    assert "y" * 501 not in note


def test_result_error_text_is_bounded_before_the_cap() -> None:
    # Catches: a huge sandbox error flooding the next user message.
    # The worker reports code errors as results, pre-composing
    # f"{type(exc).__name__}: {exc}" into result.error.
    error = "ValueError: " + "y" * 10000
    llm = _LLM([_reply("print('x')"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [
            _Result("error", stdout="x", error=error),
            _Result("final", final_answer="done"),
        ]
    )
    out = _run(llm, sbx)
    note = (
        feedback.ERROR_MARK
        + " ValueError: "
        + "y" * 488
        + feedback.TRUNCATED_NOTE.format(dropped=9512)
    )
    assert out.steps[0].sandbox_output == "x\n" + note
    assert len(out.steps[0].sandbox_output) < 1000
    assert "y" * 489 not in out.steps[0].sandbox_output
    content = llm.calls[1]["messages"][-1]["content"]
    assert content == "Observation:\n" + "x\n" + note


def test_result_error_at_the_bound_stays_verbatim() -> None:
    # Catches: truncating a result error that fits the 500-character bound.
    error = "ValueError: " + "y" * 488  # exactly 500 characters
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [
            _Result("error", error=error),
            _Result("final", final_answer="done"),
        ]
    )
    _run(llm, sbx)
    content = llm.calls[1]["messages"][-1]["content"]
    assert content == "Observation:\n" + feedback.ERROR_MARK + " " + error


def test_sandbox_failure_keeps_its_partial_stdout() -> None:
    # Catches: a raising sandbox losing the output it already produced.
    failure = RuntimeError("broken")
    failure.stdout = "before"
    llm = _LLM([_reply("print(1)")])
    sbx = _Sandbox([failure])
    out = _run(llm, sbx)
    assert out.steps[0].sandbox_output.startswith("before")
    assert "[ERROR] RuntimeError: broken" in out.steps[0].sandbox_output


def test_llm_gets_stop_sequence_cap_and_deadline() -> None:
    # Catches: the model call missing stop, cap or the task deadline.
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [_Result("ok", stdout="1"), _Result("final", final_answer="done")]
    )
    out = _run(llm, sbx)
    first = llm.calls[0]
    assert first["stop"] == ["\nObservation:"]
    assert first["max_tokens"] == 700
    assert first["deadline"] == sbx.calls[0][1]
    assert out.error is None


def test_output_cap_shrinks_with_consumed_output() -> None:
    # Catches: a fixed max_tokens ignoring the consumed budget.
    llm = _LLM(
        [
            _response(_reply_text("print(1)"), output_tokens=800),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [_Result("ok", stdout="1"), _Result("final", final_answer="done")]
    )
    _run(llm, sbx)
    assert llm.calls[1]["max_tokens"] == 550


def test_conversation_starts_with_system_and_task() -> None:
    # Catches: a first prompt missing the system or the task message.
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="done")])
    out = _run(llm, sbx)
    expected = [
        {"role": "system", "content": build_system_prompt(MANUAL, "mbpp")},
        {"role": "user", "content": "Solve it."},
    ]
    assert llm.calls[0]["messages"] == expected
    assert out.system_prompt == expected[0]["content"]


def test_assistant_reply_is_kept_verbatim() -> None:
    # Catches: a doctored or trimmed assistant message in the history.
    text = (
        "Thought: step one.\n```python\nprint(1)\n```\n"
        "The output looks right, so next I will submit."
    )
    llm = _LLM([_response(text), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [_Result("ok", stdout="1"), _Result("final", final_answer="done")]
    )
    _run(llm, sbx)
    assert llm.calls[1]["messages"][-2] == {
        "role": "assistant",
        "content": text,
    }


def test_long_output_is_truncated_with_a_note() -> None:
    # Catches: an oversized stdout flooding the observation.
    llm = _LLM([_reply("print(1)"), _reply("final_answer(code)")])
    sbx = _Sandbox(
        [
            _Result("ok", stdout="a" * 200),
            _Result("final", final_answer="done"),
        ]
    )
    _run(llm, sbx, observation_cap=50)
    content = llm.calls[1]["messages"][-1]["content"]
    note = feedback.TRUNCATED_NOTE.format(dropped=150)
    assert content == "Observation:\n" + "a" * 50 + note


def test_notes_survive_a_truncated_output() -> None:
    # Catches: the feedback notes being cut by the output cap.
    llm = _LLM(
        [
            _reply("print(1)"),
            _reply("print(1)"),
            _reply("final_answer(code)"),
        ]
    )
    sbx = _Sandbox(
        [
            _Result("ok", stdout="a" * 200),
            _Result("ok", stdout="a" * 200),
            _Result("final", final_answer="done"),
        ]
    )
    _run(llm, sbx, observation_cap=10)
    content = llm.calls[2]["messages"][-1]["content"]
    note = feedback.TRUNCATED_NOTE.format(dropped=190)
    assert note in content
    assert feedback.STRATEGY_NUDGE in content
    assert content.index(feedback.STRATEGY_NUDGE) > content.index(note)


def test_unknown_benchmark_is_a_loop_error() -> None:
    # Catches: an unknown benchmark raising out of the loop.
    llm = _LLM([])
    sbx = _Sandbox([])
    loop = AgentLoop(llm, sbx, MANUAL, LIMITS, "test-model")
    out = loop.run("Solve it.", "other", 7)
    assert isinstance(out, SolutionOutput)
    assert out.error is not None
    assert out.error.startswith("Agent loop failed:")
    assert out.steps == []


def test_task_id_is_a_string() -> None:
    # Catches: a numeric task id stored as an int in the output.
    llm = _LLM([_reply("final_answer(code)")])
    sbx = _Sandbox([_Result("final", final_answer="done")])
    out = _run(llm, sbx)
    assert out.task_id == "7"
    assert out.benchmark == "mbpp"
