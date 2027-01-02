"""The CLI starts a Worker and runs Python code entered by the user.
T09 L463-469 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import argparse
import codeop
import io
import os
import sys
from pathlib import Path

from contracts import ToolArguments, ToolInfo, ToolReply
from mcp_client.dispatcher import ToolDispatcher
from mcp_client.manager import MCPClientManager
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


def _mcp_usage_error(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """The CLI refuses two MCP options or a blank one."""
    # The message names --mcp-server, the second connection asked for.
    if args.mcp_stdio is not None and args.mcp_server is not None:
        parser.error("--mcp-server cannot be combined with --mcp-stdio")
    # A whitespace-only value would only fail later as a connect error.
    if args.mcp_stdio is not None and not args.mcp_stdio.strip():
        parser.error("--mcp-stdio needs a shell command line")
    if args.mcp_server is not None and not args.mcp_server.strip():
        parser.error("--mcp-server needs a URL")


def _connect_tools(
    option: str, target: str
) -> tuple[MCPClientManager | None, list[ToolInfo]]:
    """Connect to one MCP server, or report and continue without it."""
    manager = MCPClientManager()
    try:
        try:
            if option == "--mcp-server":
                manager.connect_http(target)
            else:
                manager.connect_stdio(target)
            tools = manager.list_tools()
        except Exception as exc:  # noqa: BLE001
            # The target and the SDK's text may carry a token: stderr
            # gets the option and a reason, nothing else.
            timed_out = "timed out" in str(exc)
            reason = "timed out" if timed_out else "connection failed"
            raise ValueError(f"{option}: {reason}") from None
        # Building the dispatcher rejects colliding python names.
        ToolDispatcher(manager, tools)
    except (KeyboardInterrupt, SystemExit):
        # An interrupt during connect must still close the client.
        manager.close()
        raise
    except Exception as exc:  # noqa: BLE001
        # One stderr line; the REPL keeps running without tools.
        reason = " ".join(str(exc).split())[:300]
        print(
            f"sandbox: cannot set up MCP tools: {reason}."
            " Continuing without MCP tools.",
            file=sys.stderr,
        )
        manager.close()
        return None, []
    return manager, tools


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
        help="Connect a local MCP server (a shell command line)",
    )
    parser.add_argument(
        "--mcp-server",
        metavar="URL",
        help="Connect a streamable HTTP MCP server at URL",
    )
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))
    _mcp_usage_error(parser, args)

    # The client is closed by the finally below once it exists; from
    # the first connect onward every failure takes the session's exit
    # paths.
    manager: MCPClientManager | None = None
    try:
        # The MCP server's tools become functions inside the Worker.
        tools: list[ToolInfo] = []
        dispatcher: _NoToolsDispatcher | ToolDispatcher = _NoToolsDispatcher()
        if args.mcp_server is not None:
            manager, tools = _connect_tools("--mcp-server", args.mcp_server)
        elif args.mcp_stdio is not None:
            manager, tools = _connect_tools("--mcp-stdio", args.mcp_stdio)
        if manager is not None:
            dispatcher = ToolDispatcher(manager, tools)
        # Escape characters that the terminal's encoding cannot represent.
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(errors="backslashreplace")
        parent = SandboxProcess(cfg, tools, dispatcher)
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
    finally:
        # The MCP server closes after the Worker on every exit path.
        if manager is not None:
            manager.close()
