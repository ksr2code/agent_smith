"""Tests for the benchmark system prompts (T17)."""

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

import pytest

import mcp_tools_mbpp
from agent.prompts import (
    MBPP_EXAMPLE,
    MBPP_HEAD,
    SWEBENCH_EXAMPLE,
    build_system_prompt,
)
from mcp_client.manual import generate_manual
from models import SandboxConfig

CFG = SandboxConfig(
    authorized_imports=["math", "math.*", "json"],
    allowed_directories=["/testbed", "/tmp/agent"],
    max_execution_time_seconds=30,
    max_memory_mb=512,
)
TASK = "x" * 1200
REPLY = "y" * 700
OBS = "z" * 2100


@dataclass(frozen=True)
class _Tool:
    name: str
    python_name: str
    description: str
    input_schema: dict[str, Any]
    parameter_order: tuple[str, ...]


def _add() -> _Tool:
    return _Tool(
        name="add",
        python_name="add",
        description="Add two integers.",
        input_schema={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
        parameter_order=("a", "b"),
    )


def _est(s: str) -> int:
    return math.ceil(len(s) / 4)


def _head(result: str, manual: str) -> str:
    return result[: len(result) - len(manual)]


def _mbpp_budget_numbers() -> tuple[int, int, int]:
    """MBPP head chars, prompt est-tokens, 3-step input est-tokens."""
    spec = _Tool(
        name="run-tests",
        python_name="run_tests",
        description=mcp_tools_mbpp.run_tests.__doc__ or "",
        input_schema={
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "test_list": {"type": "array"},
                "test_imports": {"type": "array"},
            },
            "required": ["code", "test_list"],
        },
        parameter_order=("code", "test_list", "test_imports"),
    )
    prompt = build_system_prompt(generate_manual([spec], [], [], CFG), "mbpp")
    prompt_est = _est(prompt)
    reply_obs = _est(REPLY) + _est(OBS)
    three_steps = sum(
        prompt_est + _est(TASK) + (k - 1) * reply_obs for k in (1, 2, 3)
    )
    return len(MBPP_HEAD), prompt_est, three_steps


def test_mbpp_prompt_ends_with_the_manual_verbatim() -> None:
    # Catches: a prompt that mangles or drops the manual tail.
    manual = generate_manual([_add()], [], [], CFG)
    result = build_system_prompt(manual, "mbpp")
    assert result.endswith(manual)
    assert result.count(manual) == 1
    assert len(result) > len(manual)


def test_mbpp_head_names_slots_rules_and_budget() -> None:
    # Catches: a head losing a slot, a rule or the budget phrasing.
    manual = generate_manual([_add()], [], [], CFG)
    head = _head(build_system_prompt(manual, "mbpp"), manual)
    for token in (
        "Thought",
        "Observation",
        "run_tests",
        "(?i)print every tool result",
        "1–3 steps",
        r"final_answer\(code\)",
        "[Pp]ersist",
        "[Ii]mport",
        "(?i)same variable",
        "string literal",
        "[Mm]anual",
    ):
        assert re.search(token, head), token


def test_mbpp_head_is_under_the_size_cap() -> None:
    # Catches: a head edit pushing past the hard 1200-char cap.
    assert len(MBPP_HEAD) <= 1200


def test_mbpp_example_has_two_steps_and_submits_last() -> None:
    # Catches: an example submitting first or skipping the test step.
    assert MBPP_EXAMPLE.count("Thought:") == 2
    between, after = MBPP_EXAMPLE.split("Thought:", 2)[1:]
    assert "run_tests(" in between
    assert "final_answer(code)" in after


def test_swebench_head_items_appear_in_order() -> None:
    # Catches: a reordered head that breaks the required narrative.
    manual = generate_manual([_add()], [], [], CFG)
    head = _head(build_system_prompt(manual, "swebench"), manual)
    tokens = (
        "3 sentences",
        "(?i)one action",
        "PRINT",
        "broaden",
        "60",
        "explore",
        "reproduce",
        "verify",
        r"final_answer\(get_patch\(\)\)",
        "black box",
        "15 steps",
        "half the budget",
        "prototype",
        "/opt/miniconda3/envs/testbed",
        "NEXT step",
        "[Mm]anual",
    )
    positions = []
    for token in tokens:
        match = re.search(token, head)
        assert match, token
        positions.append(match.start())
    assert all(a < b for a, b in itertools.pairwise(positions))


def test_swebench_example_uses_generic_paths() -> None:
    # Catches: a real project name or root-level path in the example.
    for token in re.findall(r"[\w/]+\.(?:py|txt|cfg)", SWEBENCH_EXAMPLE):
        assert token.startswith(("src/", "tests/")), token
    lowered = SWEBENCH_EXAMPLE.lower()
    for name in (
        "django",
        "sympy",
        "sphinx",
        "astropy",
        "scikit",
        "sklearn",
        "matplotlib",
        "flask",
        "pytest",
        "pylint",
        "requests",
        "seaborn",
        "xarray",
        "librosa",
    ):
        assert name not in lowered, name


def test_unknown_benchmark_raises() -> None:
    # Catches: a silent prompt built for a misspelled benchmark.
    with pytest.raises(ValueError):
        build_system_prompt("m", "other")


def test_prompt_never_duplicates_tool_documentation() -> None:
    # Catches: a head restating tool docs already in the manual.
    tool = _Tool(
        name="add",
        python_name="add",
        description="SENTINEL-TOOL-DOC-7391",
        input_schema={"type": "object", "properties": {}, "required": []},
        parameter_order=(),
    )
    manual = generate_manual([tool], [], [], CFG)
    for benchmark in ("mbpp", "swebench"):
        result = build_system_prompt(manual, benchmark)
        assert result.count("SENTINEL-TOOL-DOC-7391") == 1


def test_blank_lines_around_the_manual_are_dropped() -> None:
    # Catches: padded joins creating triple blank lines in the prompt.
    result = build_system_prompt("\n\n# M\n\n", "mbpp")
    assert result.endswith("# M")
    assert result.endswith(MBPP_HEAD + "\n\n# M")
    assert result.count("# M") == 1
    assert "\n\n\n" not in result
    assert build_system_prompt("", "mbpp") == MBPP_HEAD


def test_mbpp_built_prompt_pins_example_and_rules() -> None:
    # Catches: the assembled MBPP head dropping the example or a rule.
    built = build_system_prompt("", "mbpp")
    assert MBPP_EXAMPLE in built
    assert "- ALWAYS call run_tests before submitting." in built
    assert (
        "- Reuse the SAME variable in final_answer(code):"
        " never re-type the" in built
    )


def test_swebench_built_prompt_pins_example_and_rules() -> None:
    # Catches: the assembled SWE head dropping the example or a rule.
    built = build_system_prompt("", "swebench")
    assert SWEBENCH_EXAMPLE in built
    assert (
        "- PRINT every tool result — the sandbox only reports printed"
        " output." in built
    )
    assert (
        "run_tests is a black box — never read the eval script's source."
        in built
    )


def test_three_step_run_fits_the_input_budget() -> None:
    # Catches: head or manual growth that busts the 6000-token input.
    _, _, total = _mbpp_budget_numbers()
    assert total <= 5400
    assert total <= 6000
    # A fourth request (prompt + task + three rounds) does not fit by design.
