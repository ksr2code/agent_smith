"""Tests for the dynamic sandbox manual (T14)."""

import asyncio
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Prompt, Resource

from mcp_client.manual import generate_manual
from models import SandboxConfig

CFG = SandboxConfig(
    authorized_imports=["math", "math.*", "json"],
    allowed_directories=["/testbed", "/tmp/agent"],
    max_execution_time_seconds=30,
    max_memory_mb=512,
)
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "odd_server.py"
TIMEOUT = timedelta(seconds=10)
SECONDS = 10.0


@dataclass(frozen=True)
class _Tool:
    name: str
    python_name: str
    description: str
    input_schema: dict[str, Any]
    parameter_order: tuple[str, ...]


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


def _add() -> _Tool:
    return _Tool(
        name="add",
        python_name="add",
        description="Add two integers.",
        input_schema=_schema(
            {"a": {"type": "integer"}, "b": {"type": "integer"}}, ["a", "b"]
        ),
        parameter_order=("a", "b"),
    )


def _run_tests(
    properties: dict[str, Any],
    required: list[str],
    order: tuple[str, ...],
) -> _Tool:
    return _Tool(
        name="run-tests",
        python_name="run_tests",
        description="Run a shell command and return its output.",
        input_schema=_schema(properties, required),
        parameter_order=order,
    )


def _manual(
    tools: Sequence[_Tool] = (),
    resources: Sequence[Resource] = (),
    prompts: Sequence[Prompt] = (),
) -> str:
    """Render a manual with the shared default sandbox config."""
    return generate_manual(tools, resources, prompts, CFG)


def test_tool_line_shows_name_params_and_description() -> None:
    # Catches: a tool line dropping the parameter list or description.
    assert "- `add(a, b)` — Add two integers." in _manual([_add()])


def test_renamed_tool_shows_the_raw_mcp_name() -> None:
    # Catches: a renamed tool rendered under its python alias only.
    tool = _run_tests(
        {"command": {"type": "string"}}, ["command"], ("command",)
    )
    expected = (
        "- `run_tests(command)` — Run a shell command and return its"
        " output. (MCP `run-tests`)"
    )
    assert expected in _manual([tool])
    assert "(MCP `" not in _manual([_add()])


def test_renamed_tool_without_description_shows_the_raw_name_only() -> None:
    # Catches: an empty description hiding the tool's MCP alias.
    tool = _Tool(
        name="run-tests",
        python_name="run_tests",
        description="",
        input_schema=_schema({"command": {"type": "string"}}, ["command"]),
        parameter_order=("command",),
    )
    lines = _manual([tool]).splitlines()
    assert "- `run_tests(command)` (MCP `run-tests`)" in lines


def test_optional_parameter_gets_default_none() -> None:
    # Catches: optional parameters rendered without the None default.
    tool = _run_tests(
        {
            "code": {"type": "string"},
            "test_list": {"type": "array"},
            "test_imports": {"type": "array"},
        },
        ["code", "test_list"],
        ("code", "test_list", "test_imports"),
    )
    assert "`run_tests(code, test_list, test_imports=None)`" in _manual([tool])


def test_parameter_descriptions_are_listed_under_the_tool() -> None:
    # Catches: parameter descriptions dropped or shown for bare params.
    tool = _run_tests(
        {
            "code": {"type": "string", "description": "The candidate code."},
            "test_list": {"type": "array"},
        },
        ["code", "test_list"],
        ("code", "test_list"),
    )
    lines = _manual([tool]).splitlines()
    tool_at = next(
        i for i, line in enumerate(lines) if line.startswith("- `run_tests(")
    )
    assert lines[tool_at + 1] == "  - code: The candidate code."
    assert not any(line.startswith("  - test_list:") for line in lines)


def test_limits_section_is_verbatim() -> None:
    # Catches: limits numbers or the network sentence paraphrased away.
    manual = _manual([_add()])
    assert "- Allowed imports: math, math.*, json" in manual
    assert "- Allowed directories: /testbed, /tmp/agent" in manual
    assert "- Time per step: 30 seconds. Memory: 512 MB." in manual
    assert "No direct network access — use the tools" in manual


def test_submitting_answers_lists_both_forms() -> None:
    # Catches: the submitting section losing one benchmark's form.
    manual = _manual([_add()])
    assert "final_answer(code)" in manual
    assert "final_answer(get_patch())" in manual


def test_resources_and_prompts_sections_only_when_present() -> None:
    # Catches: headings for empty lists or missed for non-empty ones.
    resource = Resource(
        uri="odd://status", name="status", description="Server status."
    )
    prompt = Prompt(name="greet", description="Write a greeting.")
    manual = _manual([_add()], [resource], [prompt])
    assert "## Resources" in manual
    assert "- `odd://status` — Server status." in manual
    assert "## Prompts" in manual
    assert "- `greet()` — Write a greeting." in manual
    bare = _manual([_add()])
    assert "## Resources" not in bare
    assert "## Prompts" not in bare


def test_resource_without_text_omits_the_separator() -> None:
    # Catches: a dangling separator after a text-less resource URI.
    resource = Resource(uri="odd://status", name="", description=None)
    lines = _manual(resources=[resource]).splitlines()
    assert "- `odd://status`" in lines
    assert not any(line.endswith(" —") for line in lines)


def test_resource_without_description_falls_back_to_its_name() -> None:
    # Catches: a resource losing its name when no description exists.
    resource = Resource(uri="odd://status", name="status", description=None)
    lines = _manual(resources=[resource]).splitlines()
    assert "- `odd://status` — status" in lines


def test_prompt_without_description_is_its_name_only() -> None:
    # Catches: a dangling separator after a description-less prompt.
    prompt = Prompt(name="greet", description=None)
    lines = _manual(prompts=[prompt]).splitlines()
    assert "- `greet()`" in lines


def test_no_tools_still_renders_a_manual() -> None:
    # Catches: an empty tool list erasing required sections.
    manual = _manual([])
    assert "## Tools" in manual
    assert "## Limits" in manual
    assert "## Submitting answers" in manual
    assert "- (no tools are available on this server)" in manual


def test_different_servers_yield_different_manuals() -> None:
    # Catches: a manual that ignores the tool descriptors entirely.
    command_tool = _run_tests(
        {"command": {"type": "string"}}, ["command"], ("command",)
    )
    odd = (
        command_tool,
        _Tool(
            name="2sum",
            python_name="_2sum",
            description="Add two integers the odd way.",
            input_schema=_schema(
                {"a": {"type": "integer"}, "b": {"type": "integer"}},
                ["a", "b"],
            ),
            parameter_order=("a", "b"),
        ),
        _Tool(
            name="final_answer",
            python_name="mcp_final_answer",
            description="Pretend to submit an answer.",
            input_schema=_schema({"value": {"type": "string"}}, ["value"]),
            parameter_order=("value",),
        ),
    )
    assert _manual([_add()]) != _manual(odd)


def test_parameter_missing_from_order_is_still_listed() -> None:
    # Catches: schema properties absent from parameter_order dropped.
    tool = _run_tests(
        {"code": {"type": "string"}, "test_list": {"type": "array"}},
        ["code", "test_list"],
        ("code",),
    )
    assert "`run_tests(code, test_list)`" in _manual([tool])


def test_duplicate_order_entries_are_listed_once() -> None:
    # Catches: a repeated parameter_order name listed twice.
    tool = _run_tests(
        {"code": {"type": "string"}, "test_list": {"type": "array"}},
        ["code", "test_list"],
        ("code", "code", "test_list"),
    )
    assert "`run_tests(code, test_list)`" in _manual([tool])


def test_schema_without_properties_renders_the_bare_name() -> None:
    # Catches: a crash or junk output for a schema without properties.
    tool = _Tool(
        name="add",
        python_name="add",
        description="Add two integers.",
        input_schema={},
        parameter_order=(),
    )
    assert "`add()`" in _manual([tool])


def test_unknown_required_name_is_ignored() -> None:
    # Catches: a required entry naming a missing parameter crashing.
    tool = _Tool(
        name="add",
        python_name="add",
        description="Add two integers.",
        input_schema=_schema(
            {"a": {"type": "integer"}, "b": {"type": "integer"}}, ["ghost"]
        ),
        parameter_order=("a", "b"),
    )
    manual = _manual([tool])
    assert "- `add(a=None, b=None)` — Add two integers." in manual
    assert "ghost" not in manual


def test_empty_description_omits_the_separator() -> None:
    # Catches: a dangling separator left behind by a blank description.
    tool = _Tool(
        name="add",
        python_name="add",
        description="",
        input_schema=_schema(
            {"a": {"type": "integer"}, "b": {"type": "integer"}}, ["a", "b"]
        ),
        parameter_order=("a", "b"),
    )
    lines = _manual([tool]).splitlines()
    assert "- `add(a, b)`" in lines
    assert not any(line.endswith(" —") for line in lines)


async def _odd_over_stdio(
    errlog: TextIO,
) -> tuple[set[str], set[str], set[str]]:
    """Spawn the odd fixture over stdio and list its capabilities."""
    params = StdioServerParameters(
        command=sys.executable, args=[str(FIXTURE_PATH)]
    )
    async with (
        stdio_client(params, errlog=errlog) as (read, write),
        ClientSession(read, write, read_timeout_seconds=TIMEOUT) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=SECONDS)
        tools = await asyncio.wait_for(session.list_tools(), timeout=SECONDS)
        resources = await asyncio.wait_for(
            session.list_resources(), timeout=SECONDS
        )
        prompts = await asyncio.wait_for(
            session.list_prompts(), timeout=SECONDS
        )
        return (
            {tool.name for tool in tools.tools},
            {str(res.uri) for res in resources.resources},
            {prompt.name for prompt in prompts.prompts},
        )


def test_odd_server_fixture_serves_odd_names() -> None:
    # Catches: an SDK pin or fixture change breaking odd-name servers.
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        names, uris, prompts = asyncio.run(_odd_over_stdio(errlog))
    assert names == {"run-tests", "2sum", "final_answer"}
    assert uris == {"odd://status"}
    assert prompts == {"greet"}
