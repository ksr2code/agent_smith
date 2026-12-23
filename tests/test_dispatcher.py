"""Tests for the parent-side MCP tool dispatcher (T12 leg 2a)."""

import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent

from contracts import ToolArguments, ToolInfo, ToolReply, derive_python_name
from mcp_client.dispatcher import ToolDispatcher
from mcp_client.manager import MCPClientError, MCPClientManager

LATER = 60.0
HELLO = Path(__file__).resolve().parent / "fixtures" / "hello_server.py"


class FakeManager:
    """Record call_tool calls; return a canned result or raise."""

    def __init__(
        self,
        result: CallToolResult | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, dict[str, Any], float | None]] = []

    def call_tool(
        self, name: str, arguments: Any, timeout: float | None = None
    ) -> Any:
        self.calls.append((name, dict(arguments), timeout))
        if self.error is not None:
            raise self.error
        assert self.result is not None, "no canned result configured"
        return self.result


def _tool(
    name: str,
    properties: dict[str, Any] | None = None,
    required: tuple[str, ...] = (),
) -> ToolInfo:
    """Build one ToolInfo as a server would declare it."""
    schema: dict[str, Any] = {"type": "object"}
    if properties is not None:
        schema["properties"] = properties
    if required:
        schema["required"] = list(required)
    return ToolInfo(
        name=name,
        python_name=derive_python_name(name),
        description="",
        input_schema=schema,
        parameter_order=tuple(properties or ()),
    )


def _read_tool() -> ToolInfo:
    """A tool with one required argument ``x``."""
    return _tool(
        "read-item", properties={"x": {"type": "string"}}, required=("x",)
    )


def _done_result() -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="done")], isError=False
    )


def _big_result(n_blocks: int) -> CallToolResult:
    """A multiline result well over the 8,000-char cap, trailing \\n."""
    text = "".join(f"line {i:04d}\n" for i in range(1_000))
    return CallToolResult(
        content=[TextContent(type="text", text=text) for _ in range(n_blocks)],
        isError=False,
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


def test_unknown_argument_keys_are_rejected_before_dispatch() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={"x": "1", "zz": 2}),
        deadline=time.monotonic() + LATER,
    )
    assert reply == ToolReply(is_error=True, text="unknown argument(s): zz")
    assert fake.calls == []  # the manager is never called


def test_missing_required_arguments_are_rejected() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={}),
        deadline=time.monotonic() + LATER,
    )
    assert reply == ToolReply(
        is_error=True, text="missing required argument(s): x"
    )
    assert fake.calls == []


def test_python_name_is_not_a_wire_name() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read_item",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() + LATER,
    )
    assert reply == ToolReply(is_error=True, text="unknown tool: read_item")
    assert fake.calls == []


def test_schema_without_properties_skips_key_checks() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_tool("free-form")])
    reply = dispatcher.call(
        "free-form",
        ToolArguments(values={"any": 1}),
        deadline=time.monotonic() + LATER,
    )
    assert reply.is_error is False
    assert len(fake.calls) == 1


def test_error_replies_never_carry_the_tool_error_tag() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    for name, args in (
        ("read-item", {"x": "1", "zz": 2}),
        ("read-item", {}),
        ("read_item", {"x": "1"}),
    ):
        reply = dispatcher.call(
            name, ToolArguments(values=args), deadline=time.monotonic() + LATER
        )
        assert not reply.text.startswith("[TOOL ERROR]")


def test_required_is_honoured_without_properties() -> None:
    # A schema may carry only `required` — the check must not depend
    # on `properties` existing.
    fake = FakeManager(result=_done_result())
    tool = ToolInfo(
        name="bare",
        python_name=derive_python_name("bare"),
        description="",
        input_schema={"type": "object", "required": ["x"]},
        parameter_order=("x",),
    )
    dispatcher = ToolDispatcher(fake, [tool])
    reply = dispatcher.call(
        "bare", ToolArguments(values={}), deadline=time.monotonic() + LATER
    )
    assert reply == ToolReply(
        is_error=True, text="missing required argument(s): x"
    )
    assert fake.calls == []
    ok = dispatcher.call(
        "bare",
        ToolArguments(values={"x": "1", "extra": 2}),
        deadline=time.monotonic() + LATER,
    )
    assert ok.is_error is False  # no properties: extra keys accepted
    assert len(fake.calls) == 1


def test_non_string_required_entries_are_ignored() -> None:
    # Only str entries can match str keys; mixed entries must not
    # TypeError in sorted().
    fake = FakeManager(result=_done_result())
    tool = ToolInfo(
        name="odd-required",
        python_name=derive_python_name("odd-required"),
        description="",
        input_schema={"type": "object", "required": ["x", 1, None]},
        parameter_order=("x",),
    )
    dispatcher = ToolDispatcher(fake, [tool])
    reply = dispatcher.call(
        "odd-required",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() + LATER,
    )
    assert reply.is_error is False
    assert len(fake.calls) == 1


def test_success_maps_the_result_through_format_tool_result() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() + 7.5,
    )
    assert reply == ToolReply(is_error=False, text="done")
    assert fake.calls == [
        ("read-item", {"x": "1"}, pytest.approx(7.5, abs=0.5))
    ]


@pytest.mark.parametrize("n_blocks", [1, 3])
def test_large_results_are_delivered_uncapped(n_blocks: int) -> None:
    # Guest-fed tool values are uncapped on the dispatch path
    # (docs/protocol.md §5): get_patch() needs the complete body,
    # trailing newline included, or the parent must error instead.
    result = _big_result(n_blocks)
    texts = [block.text for block in result.content]
    expected = "\n".join(texts)
    assert len(expected) > 8_000
    assert expected.endswith("\n")
    fake = FakeManager(result=result)
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() + LATER,
    )
    assert reply == ToolReply(is_error=False, text=expected)


def test_expired_deadline_returns_an_error_without_calling() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() - 1.0,
    )
    assert reply == ToolReply(
        is_error=True, text="task deadline expired before the call"
    )
    assert fake.calls == []
    assert not reply.text.startswith("[TOOL ERROR]")


def test_infinite_deadline_uses_the_manager_timeout() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item", ToolArguments(values={"x": "1"}), deadline=float("inf")
    )
    assert reply.is_error is False
    assert fake.calls == [("read-item", {"x": "1"}, None)]


def test_nan_deadline_falls_back_to_the_manager_timeout() -> None:
    fake = FakeManager(result=_done_result())
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item", ToolArguments(values={"x": "1"}), deadline=float("nan")
    )
    assert reply.is_error is False
    assert fake.calls == [("read-item", {"x": "1"}, None)]


def test_manager_errors_become_error_replies() -> None:
    fake = FakeManager(error=MCPClientError("timed out after 3.0 s"))
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() + LATER,
    )
    assert reply == ToolReply(is_error=True, text="timed out after 3.0 s")
    assert not reply.text.startswith("[TOOL ERROR]")


def test_other_exceptions_become_typed_error_replies() -> None:
    fake = FakeManager(error=OSError("boom"))
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    reply = dispatcher.call(
        "read-item",
        ToolArguments(values={"x": "1"}),
        deadline=time.monotonic() + LATER,
    )
    assert reply == ToolReply(is_error=True, text="OSError: boom")


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)])
def test_interrupts_propagate(interrupt: BaseException) -> None:
    fake = FakeManager(error=interrupt)
    dispatcher = ToolDispatcher(fake, [_read_tool()])
    with pytest.raises(type(interrupt)):
        dispatcher.call(
            "read-item",
            ToolArguments(values={"x": "1"}),
            deadline=time.monotonic() + LATER,
        )


def test_dispatcher_round_trips_hello_over_stdio() -> None:
    """The real manager over stdio: discover, construct, dispatch add."""
    manager = MCPClientManager()
    try:
        manager.connect_stdio(f"{sys.executable} {HELLO}")
        tools = manager.list_tools()
        dispatcher = ToolDispatcher(manager, tools)
        reply = dispatcher.call(
            "add",
            ToolArguments(values={"a": 1, "b": 2}),
            deadline=time.monotonic() + 10.0,
        )
        assert reply.is_error is False
        assert reply.text == "3"
        assert not reply.text.startswith("[TOOL ERROR]")
    finally:
        manager.close()
