"""The tests check the tool data the parent and Worker share.
T07 L404-407 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import pytest
from pydantic import ValidationError

from contracts import (
    ToolArguments,
    ToolDispatcher,
    ToolInfo,
    ToolReply,
    derive_python_name,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("run_tests", "run_tests"),
        ("read-file.py", "read_file_py"),
        ("2tools", "_2tools"),
        ("class", "tool_class"),
        ("", "tool_"),
        ("final_answer", "mcp_final_answer"),
        ("final-answer", "mcp_final_answer"),
    ],
)
def test_tool_name(name: str, expected: str) -> None:
    # Keep Python names valid and reserve final_answer for the worker.
    assert derive_python_name(name) == expected


def test_tool_info_keeps_mcp_server_parameter_order() -> None:
    # Keep path before limit, as listed by the MCP server.
    tool = ToolInfo(
        name="read-file",
        python_name="read_file",
        description="Read a file.",
        input_schema={"properties": {"path": {}, "limit": {}}},
        parameter_order=("path", "limit"),
    )
    assert tool.parameter_order == ("path", "limit")


def test_wrong_python_name_fails() -> None:
    # Reject a label that disagrees with the shared naming rule.
    with pytest.raises(ValidationError, match="python_name"):
        ToolInfo(
            name="read-file",
            python_name="final_answer",
            description="Read a file.",
            input_schema={},
            parameter_order=(),
        )


@pytest.mark.parametrize("bad", [{1: "x"}, object(), float("inf")])
def test_invalid_nested_arguments_fail(bad: object) -> None:
    # Check values inside lists too.
    with pytest.raises(ValidationError):
        ToolArguments.model_validate({"values": {"items": [bad]}})


def test_dispatcher_receives_deadline() -> None:
    # The parent passes the tool deadline using "deadline=...".
    class Echo:
        def call(
            self, name: str, arguments: ToolArguments, *, deadline: float
        ) -> ToolReply:
            assert name == "echo"
            assert arguments.values == {"items": [1, None, True]}
            assert deadline == 12.5
            return ToolReply(is_error=False, text="ok")

    dispatcher: ToolDispatcher = Echo()
    args = ToolArguments(values={"items": [1, None, True]})
    reply = dispatcher.call("echo", args, deadline=12.5)
    assert not reply.is_error
    assert reply.text == "ok"
