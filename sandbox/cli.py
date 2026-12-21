"""Command-line entry point for a sandbox session."""

import argparse
import sys
from pathlib import Path

from contracts import ToolArguments, ToolReply
from sandbox.config import ConfigError, load_config
from sandbox.process import SandboxProcess


class _NoToolsDispatcher:
    """Dispatcher for a session without an MCP server."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        return ToolReply(is_error=True, text="No tools configured")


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
            # Write the worker output to the CLI stdout for the user to see.
            sys.stdout.write(result.stdout)
    finally:
        parent.shutdown()
