"""Tests for the parent-side MCP tool dispatcher (T12 leg 2a)."""

from typing import Any

import pytest

from contracts import ToolInfo, derive_python_name
from mcp_client.dispatcher import ToolDispatcher


class FakeManager:
    """Record call_tool calls; return a canned result or raise."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], float | None]] = []

    def call_tool(
        self, name: str, arguments: Any, timeout: float | None = None
    ) -> Any:
        self.calls.append((name, dict(arguments), timeout))
        raise AssertionError("FakeManager was not given a result or error")


def _tool(name: str) -> ToolInfo:
    """Build one ToolInfo as a server would declare it."""
    return ToolInfo(
        name=name,
        python_name=derive_python_name(name),
        description="",
        input_schema={"type": "object"},
        parameter_order=(),
    )


def test_two_wire_names_with_one_python_name_fail_closed() -> None:
    with pytest.raises(ValueError) as err:
        ToolDispatcher(FakeManager(), [_tool("a-b"), _tool("a.b")])
    assert "'a-b'" in str(err.value)
    assert "'a.b'" in str(err.value)


def test_the_same_wire_name_twice_is_not_a_collision() -> None:
    ToolDispatcher(FakeManager(), [_tool("a-b"), _tool("a-b")])


def test_empty_tool_list_is_allowed() -> None:
    ToolDispatcher(FakeManager(), [])


def test_no_collision_passes() -> None:
    ToolDispatcher(FakeManager(), [_tool("read-item"), _tool("write_item")])
