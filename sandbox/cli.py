"""Command-line entry point for a sandbox session."""

import argparse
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
    """Load the requested configuration before starting the worker."""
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
    finally:
        parent.shutdown()
