"""The parent-side dispatcher from tool calls to MCP calls (T12)."""

import math
import time
from collections.abc import Sequence

from contracts import JsonObject, ToolArguments, ToolInfo, ToolReply
from mcp_client.formatting import format_tool_result
from mcp_client.manager import MCPClientError, MCPClientManager


class ToolDispatcher:
    """Serve ``contracts.ToolDispatcher`` calls over a client manager.

    The parent passes the MCP server's wire name (``ToolInfo.name``) —
    the worker's stub already resolved ``python_name`` to it.
    """

    def __init__(
        self, manager: MCPClientManager, tools: Sequence[ToolInfo]
    ) -> None:
        """Index the tools by wire name; fail closed on collisions."""
        self._manager = manager
        self._tools: dict[str, ToolInfo] = {}
        wire_by_python: dict[str, str] = {}
        for tool in tools:
            self._tools[tool.name] = tool
            first = wire_by_python.get(tool.python_name)
            if first is not None and first != tool.name:
                raise ValueError(
                    f"python name {tool.python_name!r} collides between"
                    f" MCP tools {first!r} and {tool.name!r}"
                )
            wire_by_python[tool.python_name] = tool.name

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        """Validate one call at the boundary and dispatch it.

        ``[TOOL ERROR]`` is never added here: the parent prefixes a
        failed reply exactly once (docs/protocol.md §1).
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolReply(is_error=True, text=f"unknown tool: {name}")
        error = _validate(arguments.values, tool.input_schema)
        if error is not None:
            return ToolReply(is_error=True, text=error)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ToolReply(
                is_error=True, text="task deadline expired before the call"
            )
        # An infinite (REPL) or NaN deadline never reaches timedelta as
        # infinity: the manager falls back to its own timeout.
        timeout = None if not math.isfinite(remaining) else remaining
        try:
            result = self._manager.call_tool(
                name, arguments.values, timeout=timeout
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except MCPClientError as exc:
            return ToolReply(is_error=True, text=str(exc))
        except Exception as exc:  # noqa: BLE001
            return ToolReply(
                is_error=True, text=f"{type(exc).__name__}: {exc}"
            )
        # Guest-fed tool values are uncapped on the dispatch path
        # (docs/protocol.md §5): a complete patch or an explicit error.
        # Observation caps apply only when formatting for the LLM.
        return ToolReply(
            is_error=False, text=format_tool_result(result, cap=None)
        )


def _validate(values: JsonObject, schema: JsonObject) -> str | None:
    """Check values against the schema; the error text, or None.

    A schema without a dict ``properties`` accepts every key (a
    free-form tool); ``required`` counts only when it is a list.
    """
    properties = schema.get("properties")
    if isinstance(properties, dict):
        unknown = sorted(set(values) - set(properties))
        if unknown:
            return "unknown argument(s): " + ", ".join(unknown)
    required = schema.get("required")
    if isinstance(required, list):
        names = {key for key in required if isinstance(key, str)}
        missing = sorted(names - set(values))
        if missing:
            return "missing required argument(s): " + ", ".join(missing)
    return None
