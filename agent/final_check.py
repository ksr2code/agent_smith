"""Final-answer validation: the task's public tests re-run on the
answer in a FRESH sandbox per check (the measured baseline — a
persistent sandbox can mask a missing import).

Veto rule: an answer is accepted if and only if the fresh run of the
grader-assembled code reports status "ok". "error", "timeout" and
"killed" veto. A plumbing failure (SandboxError) or an expired
deadline is not a verdict: the validator raises FinalCheckUnavailable
so the model is asked again — acceptance still requires an actual ok.
"""

import contextlib
import time
from typing import TYPE_CHECKING

from contracts import ToolArguments, ToolReply
from mcp_tools_mbpp import _assemble
from models import SandboxConfig
from sandbox.process import SandboxError, SandboxProcess

if TYPE_CHECKING:
    from agent.loop import FinalValidator


class FinalCheckUnavailable(SandboxError):
    """The check itself could not run; not evidence against the answer."""


class FinalCheckDeadlineExceeded(FinalCheckUnavailable):
    """The task deadline passed before the check could run."""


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
) -> "FinalValidator":
    """Build a check that re-runs the grader-ordered tests on one
    answer in a fresh sandbox per call."""

    def validate(answer: str) -> bool:
        if time.monotonic() >= deadline:
            raise FinalCheckDeadlineExceeded(
                "the task deadline expired before the final check"
            )
        process = SandboxProcess(cfg, [], _NoTools())
        try:
            result = process.execute(
                _assemble(answer, test_imports, test_list),
                task_deadline=deadline,
            )
        except SandboxError as exc:
            # Plumbing failure, not a verdict: the loop asks again.
            raise FinalCheckUnavailable(
                str(exc) or type(exc).__name__
            ) from exc
        finally:
            # Teardown noise must not overwrite the verdict.
            with contextlib.suppress(Exception):
                process.shutdown()
        return result.status == "ok"

    return validate
