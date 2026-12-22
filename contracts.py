"""Shared tool names, arguments and replies for the worker and MCP client."""

import keyword
import re
from typing import Protocol, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    ValidationInfo,
    field_validator,
)

JsonObject: TypeAlias = dict[str, JsonValue]


def derive_python_name(name: str) -> str:
    """Convert an MCP server tool name to a Python function name."""
    candidate = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    # Keep final_answer available for the worker's own submit function.
    if candidate == "final_answer":
        return "mcp_final_answer"
    if not candidate.strip("_") or keyword.iskeyword(candidate):
        return "tool_" + candidate
    if candidate[0].isdigit():
        return "_" + candidate
    return candidate


class _ToolModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, frozen=True
    )


class ToolInfo(_ToolModel):
    """Describe a tool and keep the parameter order from the MCP server."""

    name: str
    python_name: str
    description: str
    input_schema: JsonObject
    # Keep MCP server order so positional arguments map to the right names.
    parameter_order: tuple[str, ...]

    # Check that the supplied Python name matches the original tool name.
    @field_validator("python_name")
    @staticmethod
    def check_python_name(value: str, info: ValidationInfo) -> str:
        name = info.data.get("name")
        if name is not None and value != derive_python_name(name):
            raise ValueError("Python name does not match the tool name")
        return value


class ToolArguments(_ToolModel):
    """Values supplied for one tool call."""

    values: JsonObject


class ToolReply(_ToolModel):
    """The tool's text and whether the call failed."""

    is_error: bool
    text: str


class ToolDispatcher(Protocol):
    """The parent uses the tool's original name on the MCP server."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        """Use the absolute deadline supplied by the caller."""
        # ... marks the missing body. Each dispatcher implements call().
        ...
