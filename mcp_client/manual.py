"""Dynamic sandbox manual rendered for the model on every step (T14)."""

from collections.abc import Sequence
from typing import Any, Protocol

from mcp.types import Prompt, Resource

from models import SandboxConfig

_HEADER = "# Sandbox manual"
_NO_TOOLS = "- (no tools are available on this server)"
_SUBMIT = (
    "- Call final_answer exactly once. MBPP: final_answer(code). "
    "SWE-bench: final_answer(get_patch())."
)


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
    required = tool.input_schema.get("required")
    if not isinstance(required, (list, tuple)):
        required = ()
    ordered = list(
        dict.fromkeys(n for n in tool.parameter_order if n in properties)
    )
    ordered += [n for n in properties if n not in ordered]
    return ", ".join(n if n in required else f"{n}=None" for n in ordered)


def _parameter_lines(tool: ToolSpec) -> list[str]:
    lines = []
    for name, prop in _properties(tool).items():
        if isinstance(prop, dict) and prop.get("description"):
            lines.append(f"  - {name}: {prop['description']}")
    return lines


def _properties(tool: ToolSpec) -> dict[str, Any]:
    properties = tool.input_schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    return properties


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
        lines.append(line)
    return "\n".join(lines)


def _prompt_args(prompt: Prompt) -> str:
    if not prompt.arguments:
        return ""
    return ", ".join(
        arg.name if arg.required else f"{arg.name}=None"
        for arg in prompt.arguments
    )
