"""Tests for the per-task budget (T18)."""

import pytest

from agent.limits import Budget
from llm.client import LLMResponse


class _Clock:
    """Settable clock standing in for ``time.monotonic``."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _response(inp: int, out: int) -> LLMResponse:
    return LLMResponse(
        text="",
        input_tokens=inp,
        output_tokens=out,
        request_time_ms=1.0,
        retries=0,
        api_url="",
        model_name="m",
        finish_reason="stop",
        usage_raw={},
    )


def test_fresh_budget_allows_the_first_call() -> None:
    # Catches: a budget that stops before the model's first call.
    clock = _Clock(100.0)
    fresh = Budget(5, 6000, 1500, 120.0, clock=clock)
    assert fresh.verdict() is None
    tight = Budget(1, 6000, 1500, 120.0, clock=clock)
    assert tight.verdict() is None


def test_iteration_limit_stops_before_the_next_call() -> None:
    # Catches: an off-by-one stopping a step early or allowing one extra.
    clock = _Clock(100.0)
    budget = Budget(2, 6000, 1500, 120.0, clock=clock)
    budget.consume(_response(10, 10))
    assert budget.verdict() is None
    budget.consume(_response(10, 10))
    reason = budget.verdict()
    assert reason is not None
    assert reason.startswith("Budget exhausted:")


def test_input_tokens_stop_at_ninety_percent() -> None:
    # Catches: a threshold letting the next call overflow the input cap.
    clock = _Clock(100.0)
    budget = Budget(10, 6000, 1500, 120.0, clock=clock)
    budget.consume(_response(5399, 0))
    assert budget.verdict() is None
    budget.consume(_response(1, 0))
    assert budget.verdict() == "Budget exhausted: input token budget reached"


def test_output_tokens_stop_at_ninety_percent() -> None:
    # Catches: a threshold letting the next call overflow the output cap.
    clock = _Clock(100.0)
    budget = Budget(10, 6000, 1500, 120.0, clock=clock)
    budget.consume(_response(0, 1349))
    assert budget.verdict() is None
    budget.consume(_response(0, 1))
    assert budget.verdict() == "Budget exhausted: output token budget reached"


def test_overrun_names_input_tokens_over_the_hard_cap() -> None:
    # Catches: a hard input overrun the verdict guard never sees.
    clock = _Clock(0.0)
    budget = Budget(10, 6000, 1500, 120.0, clock=clock)
    budget.consume(_response(6000, 10))
    assert budget.overrun() is None
    budget.consume(_response(1, 0))
    assert budget.overrun() == "input tokens"


def test_overrun_names_output_tokens_over_the_hard_cap() -> None:
    # Catches: a hard output overrun the verdict guard never sees.
    clock = _Clock(0.0)
    budget = Budget(10, 6000, 1500, 120.0, clock=clock)
    budget.consume(_response(0, 1500))
    assert budget.overrun() is None
    budget.consume(_response(0, 1))
    assert budget.overrun() == "output tokens"


def test_time_limit_subtracts_the_reserve() -> None:
    # Catches: a deadline that ignores the final-answer time reserve.
    clock = _Clock(100.0)
    budget = Budget(10, 6000, 1500, 120.0, clock=clock)
    clock.now = 100.0 + 104.9
    assert budget.verdict() is None
    clock.now = 100.0 + 105.0
    assert budget.verdict() == "Budget exhausted: time budget reached"


def test_reasons_carry_the_contract_prefix() -> None:
    # Catches: a reworded reason breaking the budget-stop contract prefix.
    clock = _Clock(0.0)
    by_iteration = Budget(1, 6000, 1500, 120.0, clock=clock)
    by_iteration.consume(_response(0, 0))
    by_input = Budget(10, 6000, 1500, 120.0, clock=clock)
    by_input.consume(_response(5400, 0))
    by_output = Budget(10, 6000, 1500, 120.0, clock=clock)
    by_output.consume(_response(0, 1350))
    by_time = Budget(10, 6000, 1500, 120.0, clock=clock)
    clock.now = 105.0
    reasons = (
        by_iteration.verdict(),
        by_input.verdict(),
        by_output.verdict(),
        by_time.verdict(),
    )
    assert all(r.startswith("Budget exhausted:") for r in reasons)


def test_output_cap_starts_at_seven_hundred_and_shrinks() -> None:
    # Catches: a cap that starves the model or ignores the size floor.
    clock = _Clock(0.0)
    budget = Budget(10, 6000, 1500, 120.0, clock=clock)
    assert budget.output_cap() == 700
    budget.consume(_response(0, 800))
    assert budget.output_cap() == 550
    budget.consume(_response(0, 500))
    assert budget.output_cap() == 100


def test_deadline_is_start_plus_time_minus_reserve() -> None:
    # Catches: a deadline computed from the wrong origin or reserve.
    clock = _Clock(100.0)
    budget = Budget(10, 6000, 1500, 120.0, reserve_seconds=15.0, clock=clock)
    assert budget.started == 100.0
    assert budget.deadline == budget.started + 105.0


def test_impossible_limits_raise() -> None:
    # Catches: limits that loop forever or leave no room for one step.
    clock = _Clock(0.0)
    with pytest.raises(ValueError):
        Budget(0, 6000, 1500, 120.0, clock=clock)
    with pytest.raises(ValueError):
        Budget(5, 0, 1500, 120.0, clock=clock)
    with pytest.raises(ValueError):
        Budget(5, 6000, 0, 120.0, clock=clock)
    with pytest.raises(ValueError):
        Budget(5, 6000, 1500, 15.0, clock=clock)
