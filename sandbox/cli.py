"""Command-line entry point for a sandbox session."""

import argparse
import sys
from pathlib import Path

from contracts import ToolArguments, ToolReply
from sandbox.config import ConfigError, load_config
from sandbox.process import ExecutionResult, SandboxError, SandboxProcess


class _NoToolsDispatcher:
    """Dispatcher for a session without an MCP server."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        return ToolReply(is_error=True, text="No tools configured")


def _write_output(text: str) -> None:
    """Write worker output and leave the next prompt on a new line."""
    sys.stdout.write(text)
    if text and not text.endswith("\n"):
        print()


def _show_result(result: ExecutionResult) -> None:
    """Display captured stdout and label any final answer or failure.

    Show failure details with their status: error, timeout, or killed.
    """
    _write_output(result.stdout)
    if result.status == "final":
        print(f"[final_answer] {result.final_answer}")
    elif result.error is not None:
        print(f"[{result.status}] {result.error}")


def _run_session(parent: SandboxProcess) -> None:
    """Keep one worker session open until exit, EOF or an interruption."""
    try:
        parent.start()
        while True:
            try:
                code = input("sandbox> ")
            except EOFError:
                break
            if code.strip() == "exit":
                break
            if not code.strip():
                continue

            # The REPL (Read-Eval-Print Loop) has no task deadline.
            # Each entry still has its own execution time limit.
            result = parent.execute(code, task_deadline=float("inf"))
            _show_result(result)
    finally:
        parent.shutdown()


def main(argv: list[str] | None = None) -> None:
    """Load the configuration and run the interactive session."""
    parser = argparse.ArgumentParser(prog="sandbox")
    parser.add_argument(
        "config", nargs="?", type=Path, help="Optional JSON configuration file"
    )
    parser.add_argument(
        "--mcp-stdio",
        metavar="COMMAND",
        help="Reserved for a local MCP server command. Currently inactive.",
    )
    parser.add_argument(
        "--mcp-server",
        metavar="URL",
        help="Reserved for HTTP MCP connections. Currently inactive.",
    )
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))

    # These options record how the user wants to connect. Until T12 adds
    # the client, the CLI cannot start a server or discover its tools.
    if args.mcp_stdio is not None or args.mcp_server is not None:
        print(
            "sandbox: MCP support is pending. No connection was attempted. "
            "Continuing without MCP tools.",
            file=sys.stderr,
        )
    parent = SandboxProcess(cfg, [], _NoToolsDispatcher())
    try:
        _run_session(parent)
    except KeyboardInterrupt:
        # After Ctrl+C, write just a newline to stderr.
        print(file=sys.stderr)
        # Python uses 130 as the CLI exit code without printing it.
        raise SystemExit(130) from None
    except SandboxError as exc:
        # The parent raises SandboxError for worker or protocol failures.
        # In process.py, execute() collects the worker's printed text in
        # output. SandboxError(message, output) saves that second argument
        # as self.stdout. Here, exc.stdout is the text received before
        # the failure, or an empty string if nothing was received.
        _write_output(exc.stdout)
        # {exc} gives the failure reason. Python prints the full message
        # to stderr and exits with code 1.
        raise SystemExit(f"sandbox: {exc}") from None
