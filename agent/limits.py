"""Per-task budget: iteration, token and time accounting."""

import time
from collections.abc import Callable

from llm.client import LLMResponse

STEP_OUTPUT_CAP = 700
MIN_STEP_OUTPUT_CAP = 100
TOKEN_STOP_FRACTION = 0.9


class Budget:
    """Counts one task's steps, tokens and time against its limits."""

    def __init__(
        self,
        max_iterations: int,
        max_input_tokens: int,
        max_output_tokens: int,
        max_time_seconds: float,
        reserve_seconds: float = 15.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            max_iterations < 1
            or max_input_tokens < 1
            or max_output_tokens < 1
            or max_time_seconds <= reserve_seconds
        ):
            raise ValueError("budget limits must leave room for one step")
        self._clock = clock
        self._started = clock()
        self._max_iterations = max_iterations
        self._max_input_tokens = max_input_tokens
        self._max_output_tokens = max_output_tokens
        self._max_time_seconds = max_time_seconds
        self._reserve_seconds = reserve_seconds
        self._iterations = 0
        self._input_tokens = 0
        self._output_tokens = 0

    @property
    def iterations(self) -> int:
        return self._iterations

    @property
    def input_tokens(self) -> int:
        return self._input_tokens

    @property
    def output_tokens(self) -> int:
        return self._output_tokens

    @property
    def started(self) -> float:
        return self._started

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    @property
    def max_input_tokens(self) -> int:
        return self._max_input_tokens

    @property
    def max_output_tokens(self) -> int:
        return self._max_output_tokens

    @property
    def max_time_seconds(self) -> float:
        return self._max_time_seconds

    @property
    def reserve_seconds(self) -> float:
        return self._reserve_seconds

    @property
    def deadline(self) -> float:
        return self._started + self._max_time_seconds - self._reserve_seconds

    def consume(self, response: LLMResponse) -> None:
        """Records one completed call and its token usage."""
        self._iterations += 1
        self._input_tokens += response.input_tokens
        self._output_tokens += response.output_tokens

    def overrun(self) -> str | None:
        """The hard token limit crossed by the consumption, or None."""
        if self._input_tokens > self._max_input_tokens:
            return "input tokens"
        if self._output_tokens > self._max_output_tokens:
            return "output tokens"
        return None

    def output_cap(self) -> int:
        """Output tokens the next step may request from the model."""
        allowance = (
            int(TOKEN_STOP_FRACTION * self._max_output_tokens)
            - self._output_tokens
        )
        return min(STEP_OUTPUT_CAP, max(MIN_STEP_OUTPUT_CAP, allowance))

    def verdict(self) -> str | None:
        """The stop reason before the next call, or None to continue."""
        if self._iterations >= self._max_iterations:
            return "Budget exhausted: iteration limit reached"
        if self._input_tokens >= TOKEN_STOP_FRACTION * self._max_input_tokens:
            return "Budget exhausted: input token budget reached"
        if (
            self._output_tokens
            >= TOKEN_STOP_FRACTION * self._max_output_tokens
        ):
            return "Budget exhausted: output token budget reached"
        if self._clock() - self._started >= (
            self._max_time_seconds - self._reserve_seconds
        ):
            return "Budget exhausted: time budget reached"
        return None
