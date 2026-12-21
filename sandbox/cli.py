"""Command-line entry point for a sandbox session."""

import argparse
import sys
from pathlib import Path

from contracts import ToolArguments, ToolReply
from sandbox.config import ConfigError, load_config
from sandbox.process import ExecutionResult, SandboxProcess


class _NoToolsDispatcher:
    """Dispatcher for a session without an MCP server."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        return ToolReply(is_error=True, text="No tools configured")


def _show_result(result: ExecutionResult) -> None:
    """Display captured stdout and label any final answer or failure.

    Show failure details with their status: error, timeout, or killed.
    """
    # Write the worker output to the CLI stdout for the user to see.
    sys.stdout.write(result.stdout)
    if result.stdout and not result.stdout.endswith("\n"):
        print()  # Start the next message or prompt on a new line.

    if result.status == "final":
        print(f"[final_answer] {result.final_answer}")
    elif result.error is not None:
        print(f"[{result.status}] {result.error}")


def main(argv: list[str] | None = None) -> None:
    """Load the configuration and run the interactive session."""
    parser = argparse.ArgumentParser(prog="sandbox")
    parser.add_argument(
        "config", nargs="?", type=Path, help="Optional JSON configuration file"
    )
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))

    parent = SandboxProcess(cfg, [], _NoToolsDispatcher())
    try:
        parent.start()
        while True:
            try:
                code = input("sandbox> ")
            except EOFError:
                break
            if not code.strip():
                continue

            # The REPL (Read-Eval-Print Loop) has no task deadline.
            # Each entry still has its own execution time limit.
            result = parent.execute(code, task_deadline=float("inf"))
            _show_result(result)
    finally:
        parent.shutdown()
