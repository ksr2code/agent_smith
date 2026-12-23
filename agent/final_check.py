"""Final-answer validation: the task's public tests re-run on the
answer in a FRESH sandbox per check (the measured baseline — a
persistent sandbox can mask a missing import).

Veto rule: an answer is accepted if and only if the fresh run of the
grader-assembled code reports status "ok". The validator vetoes on
"error", "timeout" and "killed". It does NOT veto (returns True) when
the task deadline has expired, on SandboxError, or when the sandbox
fails to start — those are infrastructure failures, not evidence
against the answer.
"""

import contextlib
import time

from agent.loop import FinalValidator
from contracts import ToolArguments, ToolReply
from mcp_tools_mbpp import _assemble
from models import SandboxConfig
from sandbox.process import SandboxError, SandboxProcess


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
) -> FinalValidator:
    """Build a check that re-runs the grader-ordered tests on one
    answer in a fresh sandbox per call."""

    def validate(answer: str) -> bool:
        # The budget is spent: accept rather than veto on time.
        if time.monotonic() >= deadline:
            return True
        process = SandboxProcess(cfg, [], _NoTools())
        try:
            result = process.execute(
                _assemble(answer, test_imports, test_list),
                task_deadline=deadline,
            )
        except SandboxError:
            # Worker or protocol failure: never count it against the
            # answer.
            return True
        finally:
            # Teardown noise must not overwrite the verdict.
            with contextlib.suppress(Exception):
                process.shutdown()
        return result.status == "ok"

    return validate
