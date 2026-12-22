"""Callables that map worker tool calls onto MCP tool dispatches."""

from collections.abc import Callable, Sequence
from typing import Any

from contracts import ToolInfo

CallFn = Callable[[str, dict[str, Any]], Any]


def parameter_names(tool: ToolInfo) -> tuple[str, ...]:
    """Return the tool's parameter names in positional order."""
    if tool.parameter_order:
        return tool.parameter_order
    properties = tool.input_schema.get("properties")
    if isinstance(properties, dict):
        return tuple(properties)
    return ()


def build_stubs(
    tools: Sequence[ToolInfo], call_fn: CallFn
) -> dict[str, Callable[..., Any]]:
    """Build one callable per tool, keyed by its python name."""

    def _stub(tool: ToolInfo) -> Callable[..., Any]:
        names = parameter_names(tool)

        def stub(*args: Any, **kwargs: Any) -> Any:
            # Keywords merge over mapped positionals; no schema check here.
            if len(args) > len(names):
                raise TypeError(
                    f"{tool.python_name}() takes {len(names)}"
                    " positional argument(s)"
                )
            arguments = dict(zip(names, args))
            arguments.update(kwargs)
            return call_fn(tool.name, arguments)

        stub.__name__ = tool.python_name
        stub.__qualname__ = tool.python_name
        stub.__doc__ = tool.description
        return stub

    return {tool.python_name: _stub(tool) for tool in tools}
