"""Dynamic sandbox manual rendered for the model on every step (T14)."""

import json
from collections.abc import Sequence
from typing import Any, Protocol

from mcp.types import Prompt, Resource

from models import SandboxConfig

_HEADER = "# Sandbox manual"
_NO_TOOLS = "- (no tools are available on this server)"
_OMITTABLE_MARK = " (optional — omit it; do not pass None)"
_SUBMIT = (
    "- Call final_answer exactly once. MBPP: final_answer(code). "
    "SWE-bench: final_answer(get_patch())."
)
_SCALARS = {
    "integer": "int",
    "number": "float",
    "string": "str",
    "boolean": "bool",
    "object": "dict",
    "null": "None",
}
_TYPED_KEYS = ("type", "anyOf", "oneOf", "enum", "const")


class ToolSpec(Protocol):
    """Structural view of one tool descriptor."""

    name: str
    python_name: str
    description: str
    input_schema: dict[str, Any]
    parameter_order: tuple[str, ...]


def generate_manual(
    tools: Sequence[ToolSpec],
    resources: Sequence[Resource],
    prompts: Sequence[Prompt],
    cfg: SandboxConfig,
) -> str:
    """Render the sandbox manual: tools, limits, rules, extras."""
    sections = [
        _HEADER,
        _tools_section(tools),
        _limits_section(cfg),
        "## Submitting answers\n" + _SUBMIT,
    ]
    if resources:
        sections.append(_resources_section(resources))
    if prompts:
        sections.append(_prompts_section(prompts))
    return "\n\n".join(sections)


def _tools_section(tools: Sequence[ToolSpec]) -> str:
    if not tools:
        return "## Tools\n" + _NO_TOOLS
    lines = ["## Tools"]
    for tool in tools:
        lines.append(_tool_line(tool))
        lines.extend(_parameter_lines(tool))
    return "\n".join(lines)


def _tool_line(tool: ToolSpec) -> str:
    line = f"- `{tool.python_name}({_parameter_list(tool)})`"
    if tool.description:
        line += f" — {tool.description}"
    if tool.python_name != tool.name:
        line += f" (MCP `{tool.name}`)"
    return line


def _parameter_list(tool: ToolSpec) -> str:
    properties = _properties(tool)
    required = _required_names(tool)
    parts = []
    omitted = False
    for name in _ordered_names(tool):
        part = _signature_part(name, properties.get(name), name in required)
        if not part:
            omitted = True
            continue
        parts.append(f"{name}=..." if omitted else part)
    return ", ".join(parts)


def _parameter_lines(tool: ToolSpec) -> list[str]:
    properties = _properties(tool)
    required = _required_names(tool)
    lines = []
    for name, prop in properties.items():
        line = f"  - {name}: {_type_text(prop)}"
        if isinstance(prop, dict) and prop.get("description"):
            line += f" — {prop['description']}"
        if not _signature_part(name, prop, name in required):
            line += _OMITTABLE_MARK
        lines.append(line)
    return lines


def _properties(tool: ToolSpec) -> dict[str, Any]:
    properties = tool.input_schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    return properties


def _required_names(tool: ToolSpec) -> tuple[Any, ...]:
    required = tool.input_schema.get("required")
    if not isinstance(required, (list, tuple)):
        return ()
    return tuple(required)


def _ordered_names(tool: ToolSpec) -> list[str]:
    properties = _properties(tool)
    ordered = list(
        dict.fromkeys(n for n in tool.parameter_order if n in properties)
    )
    ordered += [n for n in properties if n not in ordered]
    return ordered


def _signature_part(name: str, prop: Any, required: bool) -> str:
    if required:
        return name
    if not isinstance(prop, dict):
        return ""
    if prop.get("default") is not None:
        return f"{name}={_default_text(prop['default'])}"
    if _is_nullable(prop):
        return f"{name}=None"
    return ""


def _default_text(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return repr(value)


def _is_nullable(prop: dict[str, Any]) -> bool:
    types = prop.get("type")
    if types == "null":
        return True
    if isinstance(types, list) and "null" in types:
        return True
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if not isinstance(branches, list):
            continue
        if any(
            isinstance(branch, dict) and branch.get("type") == "null"
            for branch in branches
        ):
            return True
    return False


def _type_text(prop: Any) -> str:
    """Render a JSON-schema property as a compact Python-like type."""
    if isinstance(prop, dict):
        literal = _literal_text(prop)
        if literal:
            return literal
        for key in ("anyOf", "oneOf"):
            branches = prop.get(key)
            if isinstance(branches, list) and branches:
                return " | ".join(_type_text(branch) for branch in branches)
    types = prop.get("type") if isinstance(prop, dict) else None
    if isinstance(types, list) and types:
        return " | ".join(_single_type_text(t, prop) for t in types)
    if isinstance(types, str):
        return _single_type_text(types, prop)
    return "any"


def _single_type_text(name: str, prop: dict[str, Any]) -> str:
    if name == "array":
        return _array_text(prop)
    return _SCALARS.get(name, "any")


def _array_text(prop: dict[str, Any]) -> str:
    items = prop.get("items")
    if isinstance(items, dict) and any(k in items for k in _TYPED_KEYS):
        return f"list[{_type_text(items)}]"
    return "list"


def _literal_text(prop: dict[str, Any]) -> str:
    if "const" in prop:
        return _literal_value(prop["const"])
    enum = prop.get("enum")
    if isinstance(enum, list) and enum:
        return " | ".join(_literal_value(v) for v in enum)
    return ""


def _literal_value(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value)
    return repr(value)


def _limits_section(cfg: SandboxConfig) -> str:
    return "\n".join(
        [
            "## Limits",
            f"- Allowed imports: {', '.join(cfg.authorized_imports)}",
            f"- Allowed directories: {', '.join(cfg.allowed_directories)}",
            (
                f"- Time per step: {cfg.max_execution_time_seconds}"
                f" seconds. Memory: {cfg.max_memory_mb} MB."
            ),
            "- No direct network access — use the tools.",
        ]
    )


def _resources_section(resources: Sequence[Resource]) -> str:
    lines = ["## Resources"]
    for resource in resources:
        text = resource.description or resource.name
        if text:
            lines.append(f"- `{resource.uri}` — {text}")
        else:
            lines.append(f"- `{resource.uri}`")
    return "\n".join(lines)


def _prompts_section(prompts: Sequence[Prompt]) -> str:
    lines = ["## Prompts"]
    for prompt in prompts:
        line = f"- `{prompt.name}({_prompt_args(prompt)})`"
        if prompt.description:
            line += f" — {prompt.description}"
        line += _optional_prompt_note(prompt)
        lines.append(line)
    return "\n".join(lines)


def _prompt_args(prompt: Prompt) -> str:
    if not prompt.arguments:
        return ""
    return ", ".join(arg.name for arg in prompt.arguments if arg.required)


def _optional_prompt_note(prompt: Prompt) -> str:
    optional = [
        arg.name for arg in (prompt.arguments or ()) if not arg.required
    ]
    if not optional:
        return ""
    return f" (optional — omit when unused: {', '.join(optional)})"
