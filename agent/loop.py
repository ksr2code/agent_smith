"""Agent loop: one honest SolutionOutput per task, never raising."""

import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Protocol

from agent.extract import extract_code
from agent.feedback import (
    BLANK_ANSWER_NOTE,
    EMPTY_OUTPUT,
    ERROR_MARK,
    FINAL_CHECK_FAILED,
    FINAL_CHECK_UNAVAILABLE,
    MALFORMED_NOTE,
    NO_BLOCK,
    OBSERVATION_PREFIX,
    STRATEGY_NUDGE,
    SYNTAX_ERROR_NOTE,
    TIMEOUT_NOTE,
    TRUNCATED_NOTE,
    UNKNOWN_ERROR,
)
from agent.final_check import (
    FinalCheckDeadlineExceeded,
    FinalCheckUnavailable,
)
from agent.limits import Budget
from agent.prompts import build_system_prompt
from llm.client import LLMResponse
from models import SolutionOutput, StepMetrics
from solution_io import totals_from_steps

STOP_SEQUENCE = "\nObservation:"
DEFAULT_OBSERVATION_CAP = 2000

FinalValidator = Callable[[str], bool]


class ExecutionResultLike(Protocol):
    """One sandbox execution as the loop consumes it."""

    status: str
    stdout: str
    error: str | None
    final_answer: str | None


class ChatModel(Protocol):
    """The model client surface the loop needs."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        model: str,
        stop: Sequence[str] | None = None,
        max_tokens: int | None = None,
        *,
        deadline: float | None = None,
    ) -> LLMResponse: ...


class SandboxExecutor(Protocol):
    """The sandbox surface the loop needs."""

    def execute(
        self, code: str, *, task_deadline: float
    ) -> ExecutionResultLike: ...


def _status_body(
    result: ExecutionResultLike, answer: str
) -> tuple[str, list[str]]:
    """Body text and immediate notes for a sandbox result's status."""
    if result.status == "final":
        note = FINAL_CHECK_FAILED
        if not answer.strip():
            note = BLANK_ANSWER_NOTE
        return result.stdout or "", [note]
    if result.status == "timeout":
        return result.stdout or "", [TIMEOUT_NOTE]
    if result.status == "ok":
        return result.stdout or EMPTY_OUTPUT, []
    text = _truncate(result.error or UNKNOWN_ERROR, 500)
    if text.startswith(("SyntaxError", "IndentationError")):
        return result.stdout or "", [SYNTAX_ERROR_NOTE.format(error=text)]
    return result.stdout or "", [ERROR_MARK + " " + text]


def _truncate(body: str, cap: int) -> str:
    """Cut the body to the cap, noting how many characters were dropped."""
    if len(body) <= cap:
        return body
    return body[:cap] + TRUNCATED_NOTE.format(dropped=len(body) - cap)


def _assemble(body: str, notes: Sequence[str], cap: int) -> str:
    """Truncated body, then every note on its own line."""
    observation = _truncate(body, cap)
    for note in notes:
        if observation:
            observation += "\n" + note
        else:
            observation = _truncate(note, cap)
    return observation


class AgentLoop:
    """Runs LLM-sandbox steps under the budget until a final answer."""

    def __init__(
        self,
        llm: ChatModel,
        sbx: SandboxExecutor,
        manual: str,
        limits: Mapping[str, Any],
        model: str,
        final_validator: FinalValidator | None = None,
        *,
        observation_cap: int = DEFAULT_OBSERVATION_CAP,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._llm = llm
        self._sbx = sbx
        self._manual = manual
        self._limits = limits
        self._model = model
        self._final_validator = final_validator
        self._observation_cap = observation_cap
        self._clock = clock

    def _passes_final(self, answer: str) -> bool:
        """The validator's verdict, or acceptance when none is set."""
        if self._final_validator is None:
            return True
        return bool(self._final_validator(answer))

    def _step(
        self,
        index: int,
        response: LLMResponse,
        sandbox_input: str,
        sandbox_output: str,
    ) -> StepMetrics:
        """One recorded LLM-sandbox cycle with verbatim model output."""
        return StepMetrics(
            step=index,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            request_time_ms=response.request_time_ms,
            timestamp=datetime.now(timezone.utc).isoformat(),
            api_url=response.api_url,
            model_name=response.model_name,
            llm_output=response.text,
            sandbox_input=sandbox_input,
            sandbox_output=sandbox_output,
            retries=response.retries,
        )

    def _elapsed(self, started: float | None) -> float:
        """Elapsed seconds, or 0.0 when the clock itself fails."""
        if started is None:
            return 0.0
        try:
            return max(0.0, self._clock() - started)
        except BaseException:  # noqa: BLE001 — never raising is the contract
            return 0.0

    def run(
        self,
        task_prompt: str,
        benchmark: str,
        task_id: object,
    ) -> SolutionOutput:
        started: float | None = None
        steps: list[StepMetrics] = []
        success = False
        solution = ""
        loop_error: str | None = None
        system_prompt = ""
        try:
            started = self._clock()
            budget = Budget(
                self._limits["max_iterations"],
                self._limits["max_input_tokens"],
                self._limits["max_output_tokens"],
                self._limits["max_time_seconds"],
                clock=self._clock,
            )
            task_deadline = budget.deadline
            system_prompt = build_system_prompt(self._manual, benchmark)
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": task_prompt},
            ]
            previous_code: str | None = None
            while True:
                reason = budget.verdict()
                if reason is not None:
                    loop_error = reason
                    break
                try:
                    response = self._llm.generate(
                        messages,
                        self._model,
                        stop=[STOP_SEQUENCE],
                        max_tokens=budget.output_cap(),
                        deadline=task_deadline,
                    )
                except Exception as exc:  # noqa: BLE001 — never raises
                    # out of run(); the label names the failed operation.
                    loop_error = "LLM generation failed: " + str(exc)
                    break
                budget.consume(response)
                overrun = budget.overrun()
                if overrun is not None:
                    # The reply was never sent to the sandbox: it stays
                    # in llm_output and both trace fields stay empty;
                    # the reason is recorded in the task error below.
                    steps.append(self._step(len(steps) + 1, response, "", ""))
                    loop_error = "Budget exceeded: hard " + overrun + " limit"
                    break
                extracted = extract_code(response.text)
                sandbox_input = ""
                sandbox_output = ""
                repeated = False
                ended = False
                check_reasked = False
                body = ""
                notes: list[str] = []
                if extracted.status == "no_block":
                    body = NO_BLOCK
                elif self._clock() >= task_deadline:
                    # Nothing was sent to the sandbox: both trace fields
                    # stay empty and the reason is recorded in the task
                    # error.
                    loop_error = "Task deadline exceeded"
                    ended = True
                else:
                    code = extracted.code or ""
                    sandbox_input = code
                    repeated = (
                        previous_code is not None and code == previous_code
                    )
                    previous_code = code
                    try:
                        result = self._sbx.execute(
                            code, task_deadline=task_deadline
                        )
                    except (
                        Exception,
                        KeyboardInterrupt,
                        SystemExit,
                    ) as exc:
                        note = (
                            ERROR_MARK
                            + " "
                            + type(exc).__name__
                            + ": "
                            + _truncate(str(exc), 500)
                        )
                        partial = getattr(exc, "stdout", "")
                        if not isinstance(partial, str):
                            partial = ""
                        steps.append(
                            self._step(
                                len(steps) + 1,
                                response,
                                code,
                                _assemble(
                                    partial, [note], self._observation_cap
                                ),
                            )
                        )
                        raise
                    try:
                        answer = ""
                        if result.status == "final":
                            answer = result.final_answer or ""
                        if answer.strip():
                            sandbox_output = (
                                result.stdout or "[final_answer] " + answer
                            )
                            if self._clock() >= task_deadline:
                                # Expired before validation: refuse the
                                # late answer without paying for a
                                # validator call.
                                loop_error = "Task deadline exceeded"
                                ended = True
                            else:
                                try:
                                    passed = self._passes_final(answer)
                                except FinalCheckDeadlineExceeded:
                                    # Budget death inside the check:
                                    # the task is over.
                                    loop_error = "Task deadline exceeded"
                                    ended = True
                                except FinalCheckUnavailable as exc:
                                    # Plumbing, not a verdict: the
                                    # model is asked again; acceptance
                                    # still requires an actual ok.
                                    check_reasked = True
                                    body = result.stdout or ""
                                    notes = [
                                        FINAL_CHECK_UNAVAILABLE.format(
                                            error=_truncate(str(exc), 300)
                                        )
                                    ]
                                else:
                                    if self._clock() >= task_deadline:
                                        # The validator itself crossed
                                        # the deadline: the answer
                                        # stays late.
                                        loop_error = "Task deadline exceeded"
                                        ended = True
                                    elif passed:
                                        success = True
                                        solution = answer
                                        ended = True
                                    else:
                                        body, notes = _status_body(
                                            result, answer
                                        )
                        elif result.status == "timeout" and (
                            self._clock() >= task_deadline
                        ):
                            loop_error = "Task deadline exceeded"
                            sandbox_output = _assemble(
                                result.stdout,
                                [TIMEOUT_NOTE],
                                self._observation_cap,
                            )
                            ended = True
                        else:
                            body, notes = _status_body(result, answer)
                    except (
                        Exception,
                        KeyboardInterrupt,
                        SystemExit,
                    ):
                        if result.status == "final":
                            sandbox_output = "[final_answer] " + (
                                result.final_answer or ""
                            )
                        else:
                            sandbox_output = _assemble(
                                body, notes, self._observation_cap
                            )
                        steps.append(
                            self._step(
                                len(steps) + 1,
                                response,
                                sandbox_input,
                                sandbox_output,
                            )
                        )
                        raise
                if not ended:
                    # Resubmitting after an unrun check is compliance
                    # with the re-ask, not a stuck strategy.
                    if repeated and not check_reasked:
                        notes.append(STRATEGY_NUDGE)
                    if extracted.status == "malformed":
                        notes.append(
                            MALFORMED_NOTE.format(
                                explanation=extracted.explanation or "repaired"
                            )
                        )
                    sandbox_output = _assemble(
                        body, notes, self._observation_cap
                    )
                    messages.append(
                        {"role": "assistant", "content": response.text}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": OBSERVATION_PREFIX + sandbox_output,
                        }
                    )
                steps.append(
                    self._step(
                        len(steps) + 1, response, sandbox_input, sandbox_output
                    )
                )
                if ended:
                    break
        except (
            Exception,  # noqa: BLE001 — never raising is the contract
            KeyboardInterrupt,
            SystemExit,
        ) as exc:
            loop_error = (
                "Agent loop failed: " + type(exc).__name__ + ": " + str(exc)
            )
        input_sum, output_sum, total_requests = totals_from_steps(steps)
        return SolutionOutput(
            task_id=str(task_id),
            benchmark=benchmark,
            success=success,
            solution=solution,
            iterations=len(steps),
            total_requests=total_requests,
            total_input_tokens=input_sum,
            total_output_tokens=output_sum,
            total_time_seconds=self._elapsed(started),
            steps=steps,
            system_prompt=system_prompt,
            error=loop_error,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
