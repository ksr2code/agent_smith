"""Tool-result formatting for the MCP client (T13)."""

import json
from typing import Any

from mcp.types import CallToolResult, TextContent

DEFAULT_CAP = 8_000
_ERROR_TAG = "[TOOL ERROR]"
_ERROR_PREFIX = _ERROR_TAG + " "
_TRUNC_NOTE = "[truncated {} chars]"


def format_tool_result(
    result: CallToolResult, cap: int | None = DEFAULT_CAP
) -> str:
    """Render one tool result as model-readable text; never raises."""
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        else:
            parts.append(f"[{block.type}]")
    body = "\n".join(parts)
    if not any(parts):
        body = _dump_structured(result.structuredContent)
    if result.isError and not body.startswith(_ERROR_TAG):
        body = _ERROR_PREFIX + body
    if cap is None or len(body) <= cap:
        return body
    return _truncated(body, cap)


def _dump_structured(structured: dict[str, Any] | None) -> str:
    """JSON of the structured content, or {} when it will not dump."""
    try:
        return json.dumps(structured or {})
    except (TypeError, ValueError, RecursionError):
        return "{}"


def _truncated(body: str, cap: int) -> str:
    """Head + within-cap note; tiny caps cannot keep an error mark."""
    kept = cap - 1 - len(_TRUNC_NOTE.format(0))
    while kept >= 1:
        note = _TRUNC_NOTE.format(len(body) - kept)
        if kept + 1 + len(note) <= cap:
            return body[:kept] + "\n" + note
        kept -= 1
    return _TRUNC_NOTE.format(len(body))[: max(cap, 0)]
