"""The parent-side dispatcher from tool calls to MCP calls (T12)."""

from collections.abc import Sequence

from contracts import ToolInfo
from mcp_client.manager import MCPClientManager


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
