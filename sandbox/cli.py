"""The CLI starts a Worker and runs Python code entered by the user."""

import argparse
import codeop
import io
import os
import sys
from pathlib import Path

from contracts import ToolArguments, ToolReply
from sandbox.config import ConfigError, load_config
from sandbox.process import ExecutionResult, SandboxError, SandboxProcess


class _NoToolsDispatcher:
    """The CLI uses this dispatcher when it has no MCP tools."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        return ToolReply(is_error=True, text="No tools configured")


def _write_output(text: str) -> None:
    """The CLI prints Worker output and starts the prompt on a new line."""
    sys.stdout.write(text)
    if text and not text.endswith("\n"):
        print()


def _show_result(result: ExecutionResult) -> None:
    """The CLI shows Worker output and labels the final answer or error.

    The CLI labels failure details as error, timeout or killed.
    """
    _write_output(result.stdout)
    if result.status == "final":
        print(f"[final_answer] {result.final_answer}")
    elif result.error is not None:
        print(f"[{result.status}] {result.error}")


def _needs_more_input(code: str) -> bool:
    """The CLI checks whether it should prompt for another line."""
    try:
        # exec: one-line input. single: interactive block.
        symbol = "single" if "\n" in code else "exec"
        # None: incomplete input. Keep reading.
        return codeop.compile_command(code, symbol=symbol) is None
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        # SyntaxError: invalid syntax or multiple commands in single mode.
        # ValueError: invalid literal.
        # OverflowError: e.g. a number too large for the compiler.
        # RecursionError: nesting too deep.
        # False: stop reading, even if the input has an error.
        # The Worker compiles the input and reports any errors.
        return False


def _read_code() -> str | None:
    """The CLI collects one Python block, or returns None to end input."""
    lines: list[str] = []
    while True:
        print("... " if lines else "sandbox> ", end="", flush=True)
        try:
            line = input()
        except EOFError:
            # stdin ended (Ctrl+D on an empty line or a pipe ran out).
            # Return the saved lines as code, or None if there are no lines.
            return "\n".join(lines) if lines else None
        if not lines:
            if line.strip() == "exit":
                return None
            if not line.strip():
                continue
        lines.append(line)
        # join inserts newlines between lines.
        code = "\n".join(lines)
        if not _needs_more_input(code):
            return code


def _run_session(parent: SandboxProcess) -> None:
    """The CLI sends each Python block to the same Worker while it runs."""
    try:
        parent.start()
        while (code := _read_code()) is not None:
            # The REPL (Read-Eval-Print Loop) has no task deadline.
            # The parent still limits the execution time of each block.
            _show_result(parent.execute(code, task_deadline=float("inf")))
    except (KeyboardInterrupt, SystemExit) as interrupt:
        # Only Worker-reported interrupts carry output from the current block.
        _write_output(getattr(interrupt, "stdout", ""))
        raise
    finally:
        parent.shutdown()


def main(argv: list[str] | None = None) -> None:
    """The CLI reads the user's configuration and starts the session."""
    parser = argparse.ArgumentParser(
        prog="sandbox",
        epilog="End a multiline block with a blank line. Type exit to quit.",
    )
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
    # Escape characters that the terminal's encoding cannot represent.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    parent = SandboxProcess(cfg, [], _NoToolsDispatcher())
    try:
        _run_session(parent)
    except BrokenPipeError:
        # A downstream reader closed stdout. Redirect Python's final flush.
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        raise SystemExit(1) from None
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
