"""Shared tool names, arguments and replies for the worker and MCP client.
T07 L404-407 | docs/planning/IMPLEMENTATION_PLAN.md
"""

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
    """The parent and Worker map an MCP tool name to a Python name."""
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
    """The MCP client records the server tool and its parameter order."""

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
    """The Worker supplies these argument values for one tool call."""

    values: JsonObject


class ToolReply(_ToolModel):
    """The dispatcher gives the parent the tool text and failure status."""

    is_error: bool
    text: str


class ToolDispatcher(Protocol):
    """The parent uses the tool's original name on the MCP server."""

    def call(
        self, name: str, arguments: ToolArguments, *, deadline: float
    ) -> ToolReply:
        """The parent gives the dispatcher an absolute task deadline."""
        # ... marks the missing body. Each dispatcher implements call().
        ...
