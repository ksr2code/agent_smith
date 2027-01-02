"""Worker side of the JSON Lines protocol in docs/protocol.md, section 4.
T07 L397-403 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import json
import sys
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from contracts import ToolArguments, derive_python_name
from models import SandboxConfig
from sandbox.config import load_config


class ProtocolError(Exception):
    """The Worker raises this error when a message fails a protocol check."""


class _Message(BaseModel):
    """The Worker validates the version, type and fields of each message."""

    model_config = ConfigDict(strict=True, extra="forbid")
    v: int
    type: str


class Tool(BaseModel):
    """The parent sends this description of one tool to the Worker."""

    model_config = ConfigDict(strict=True, extra="forbid")
    name: str
    description: str
    parameter_order: list[str]


class Init(_Message):
    """Message from the parent that initializes the worker.

    It supplies the worker's configuration and a list of Tool descriptions.
    """

    type: Literal["init"]
    config: dict[str, Any]
    tools: list[Tool]

    def settings(self) -> SandboxConfig:
        """The Worker fills omitted parent settings with project defaults."""
        defaults = load_config(None).model_dump()
        if self.config.keys() - defaults.keys():
            raise ProtocolError("unknown sandbox setting")
        return SandboxConfig.model_validate(
            defaults | self.config, strict=True
        )


class Execute(_Message):
    """The parent sends the Worker Python code and its execution ID."""

    type: Literal["exec"]
    exec_id: int
    code: str


class _Reply(_Message):
    """MCP tool result sent by the parent back to the worker.

    The execution and call IDs match the worker's original request.
    """

    type: Literal["tool_result"]
    exec_id: int
    call_id: int
    is_error: bool
    text: str


def receive() -> dict[str, Any]:
    """The Worker reads one complete message from the parent's pipe."""
    line = sys.stdin.buffer.readline()
    if not line.endswith(b"\n"):
        raise ProtocolError("incomplete worker message")
    try:
        data = json.loads(line.decode("utf-8"))
    except ValueError:
        raise ProtocolError("invalid worker message") from None
    if (
        not isinstance(data, dict)
        or type(data.get("v")) is not int
        or data["v"] != 1
    ):
        raise ProtocolError("invalid protocol version")
    return data


def send(kind: str, **fields: Any) -> None:
    """The Worker sends the parent a JSON line on its original stdout.

    For example, print(7) reaches the parent as a stdout message with "7".
    """
    line = json.dumps({"v": 1, "type": kind, **fields}, allow_nan=False)
    if sys.__stdout__ is None:
        raise ProtocolError("missing protocol output")
    sys.__stdout__.write(line + "\n")
    sys.__stdout__.flush()


class ToolCalls:
    """The Worker sends the parent tool requests and matches replies.

    The Worker uses execution and call IDs to match the parent's replies.
    """

    def __init__(self) -> None:
        self.exec_id = 0
        self.call_id = 0
        self.failed = False

    def make_tool_proxy(self, tool: Tool) -> Callable[..., str]:
        """The Worker builds a tool function that calls through the parent."""

        def call(*args: Any, **kwargs: Any) -> str:
            if self.failed:
                raise ProtocolError("tool channel failed")
            if len(args) > len(tool.parameter_order):
                raise TypeError("too many positional arguments")
            values = dict(zip(tool.parameter_order, args))
            if values.keys() & kwargs.keys():
                raise TypeError("duplicate tool argument")
            # Only the parent has the schema for validating extra keywords.
            arguments = ToolArguments(values=values | kwargs)
            self.call_id += 1
            send(
                "tool_call",
                exec_id=self.exec_id,
                call_id=self.call_id,
                name=tool.name,
                arguments=arguments.values,
            )
            # A caught protocol error must still end the session.
            self.failed = True
            try:
                reply = _Reply.model_validate(receive())
            except ValueError as exc:
                raise ProtocolError("invalid tool reply") from exc
            if reply.exec_id != self.exec_id or reply.call_id != self.call_id:
                raise ProtocolError("mismatched tool reply")
            self.failed = False
            if reply.is_error:
                raise RuntimeError(reply.text)
            return reply.text

        call.__doc__ = tool.description
        return call

    def build(self, tools: list[Tool]) -> dict[str, Callable[..., str]]:
        """The Worker builds Python tool functions from the parent's tool list.

        Each function sends its request to the parent and reads the reply.
        """
        functions = {}
        for tool in tools:
            name = derive_python_name(tool.name)
            # Reject empty names, name conflicts and repeated parameters.
            if (
                not tool.name
                or name in functions
                or name in {"_sbx_attr", "__builtins__", "__name__"}
                or len(set(tool.parameter_order)) != len(tool.parameter_order)
            ):
                raise ProtocolError(
                    "invalid or duplicate tool name or parameter"
                )
            functions[name] = self.make_tool_proxy(tool)
        return functions
