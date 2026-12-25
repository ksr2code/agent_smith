"""Final-answer validation: the task's public tests re-run on the
answer in a FRESH sandbox per check (the measured baseline — a
persistent sandbox can mask a missing import), or through the
run_tests MCP tool of the already-connected server.

Veto rule (both arms): an answer is accepted if and only if its fresh
run passes ("error", "timeout" and "killed" veto). A plumbing failure
— SandboxError on the sandbox arm, an error or unparsable reply on
the MCP arm — or an expired deadline is not a verdict: the validator
raises FinalCheckUnavailable so the model is asked again; acceptance
still requires an actual ok.
"""

import contextlib
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from contracts import ToolArguments, ToolDispatcher, ToolReply
from mcp_tools_mbpp import _assemble
from models import SandboxConfig
from sandbox.process import SandboxError, SandboxProcess

if TYPE_CHECKING:
    from agent.loop import FinalValidator

FINAL_CHECK_ARMS = ("sandbox", "mcp")


class FinalCheckUnavailable(SandboxError):
    """The check itself could not run; not evidence against the answer."""


class FinalCheckDeadlineExceeded(FinalCheckUnavailable):
    """The task deadline passed before the check could run."""


@dataclass
class FinalCheckLog:
    """Counters of one run's final checks; the sidecar's payload."""

    checks: int = 0
    rejections: int = 0
    infra_failures: int = 0
    durations_ms: list[int] = field(default_factory=list)
    rejected: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """The log as a plain JSON-ready mapping."""
        return {
            "checks": self.checks,
            "rejections": self.rejections,
            "infra_failures": self.infra_failures,
            "durations_ms": list(self.durations_ms),
            "rejected": list(self.rejected),
        }


class _NoTools:
    """Stand-in dispatcher: validation runs with no MCP tools."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        return ToolReply(is_error=True, text="No tools configured")


def build_final_validator(
    cfg: SandboxConfig,
    test_imports: list[str],
    test_list: list[str],
    deadline: float,
    *,
    log: FinalCheckLog | None = None,
) -> "FinalValidator":
    """Build a check that re-runs the grader-ordered tests on one
    answer in a fresh sandbox per call. With ``log``, every attempt
    records its outcome."""

    def validate(answer: str) -> bool:
        if time.monotonic() >= deadline:
            raise FinalCheckDeadlineExceeded(
                "the task deadline expired before the final check"
            )
        started = time.monotonic()
        if log is not None:
            log.checks += 1
        process = SandboxProcess(cfg, [], _NoTools())
        try:
            result = process.execute(
                _assemble(answer, test_imports, test_list),
                task_deadline=deadline,
            )
        except SandboxError as exc:
            # Plumbing failure, not a verdict: the loop asks again.
            if log is not None:
                log.infra_failures += 1
            raise FinalCheckUnavailable(
                str(exc) or type(exc).__name__
            ) from exc
        finally:
            if log is not None:
                log.durations_ms.append(
                    int((time.monotonic() - started) * 1000)
                )
            # Teardown noise must not overwrite the verdict.
            with contextlib.suppress(Exception):
                process.shutdown()
        if log is not None and result.status != "ok":
            log.rejections += 1
            log.rejected.append({"check": log.checks, "answer": answer})
        return result.status == "ok"

    return validate


def build_mcp_final_validator(
    dispatcher: ToolDispatcher,
    test_imports: list[str],
    test_list: list[str],
    deadline: float,
    *,
    log: FinalCheckLog | None = None,
) -> "FinalValidator":
    """Build a check that re-runs the public tests on one answer
    through the run_tests tool of the connected MCP server. With
    ``log``, every attempt records its outcome."""

    def validate(answer: str) -> bool:
        if time.monotonic() >= deadline:
            raise FinalCheckDeadlineExceeded(
                "the task deadline expired before the final check"
            )
        started = time.monotonic()
        if log is not None:
            log.checks += 1
        reply = dispatcher.call(
            "run_tests",
            ToolArguments(
                values={
                    "code": answer,
                    "test_list": list(test_list),
                    "test_imports": list(test_imports),
                }
            ),
            deadline=deadline,
        )
        if log is not None:
            log.durations_ms.append(int((time.monotonic() - started) * 1000))
        # Dispatcher plumbing failed, not a verdict: the loop asks
        # again.
        if reply.is_error:
            if log is not None:
                log.infra_failures += 1
            raise FinalCheckUnavailable(reply.text[:300])
        payload: object
        try:
            payload = json.loads(reply.text)
        except ValueError:
            payload = None
        success: object = None
        if isinstance(payload, dict):
            success = payload.get("success")
        if not isinstance(success, bool):
            # Unparsable or non-conforming reply: the tool's plumbing,
            # not a verdict.
            if log is not None:
                log.infra_failures += 1
            raise FinalCheckUnavailable(
                "run_tests returned an unparsable reply"
            )
        if log is not None and not success:
            log.rejections += 1
            log.rejected.append({"check": log.checks, "answer": answer})
        return success

    return validate
