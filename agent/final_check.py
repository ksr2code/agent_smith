"""Final-answer validation: the task's public tests re-run on the
answer in a FRESH sandbox per check (the measured baseline — a
persistent sandbox can mask a missing import), or through the
run_tests MCP tool of the already-connected server.

Veto rule (both arms): an answer is accepted if and only if its fresh
run passes. The validator vetoes on a definitive failed run. It does
NOT veto (returns True) when the task deadline has expired, or when
its own plumbing fails — SandboxError on the sandbox arm, an error
reply or an unparsable/non-conforming tool answer on the MCP arm.
Those are infrastructure failures, not evidence against the answer.
"""

import contextlib
import json
import time
from dataclasses import dataclass, field

from agent.loop import FinalValidator
from contracts import ToolArguments, ToolDispatcher, ToolReply
from mcp_tools_mbpp import _assemble
from models import SandboxConfig
from sandbox.process import SandboxError, SandboxProcess

FINAL_CHECK_ARMS = ("sandbox", "mcp")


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
) -> FinalValidator:
    """Build a check that re-runs the grader-ordered tests on one
    answer in a fresh sandbox per call. With ``log``, every attempt
    records its outcome."""

    def validate(answer: str) -> bool:
        # The budget is spent: accept rather than veto on time.
        if time.monotonic() >= deadline:
            return True
        started = time.monotonic()
        if log is not None:
            log.checks += 1
        process = SandboxProcess(cfg, [], _NoTools())
        try:
            result = process.execute(
                _assemble(answer, test_imports, test_list),
                task_deadline=deadline,
            )
        except SandboxError:
            # Worker or protocol failure: never count it against the
            # answer.
            if log is not None:
                log.infra_failures += 1
            return True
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
) -> FinalValidator:
    """Build a check that re-runs the public tests on one answer
    through the run_tests tool of the connected MCP server. With
    ``log``, every attempt records its outcome."""

    def validate(answer: str) -> bool:
        # The budget is spent: accept rather than veto on time.
        if time.monotonic() >= deadline:
            return True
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
        # Dispatcher plumbing failed: never count it against the
        # answer.
        if reply.is_error:
            if log is not None:
                log.infra_failures += 1
            return True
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
            # never evidence against the answer.
            if log is not None:
                log.infra_failures += 1
            return True
        if log is not None and not success:
            log.rejections += 1
            log.rejected.append({"check": log.checks, "answer": answer})
        return success

    return validate
