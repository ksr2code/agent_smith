"""Tests for the tool stubs built over the ToolInfo contracts."""

from typing import Any

import pytest

from contracts import ToolInfo, derive_python_name
from mcp_client.stubs import CallFn, build_stubs, parameter_names


def _tool(
    name: str,
    description: str = "",
    properties: dict[str, Any] | None = None,
    required: tuple[str, ...] = (),
    order: tuple[str, ...] | None = None,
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
        description=description,
        input_schema=schema,
        parameter_order=order
        if order is not None
        else tuple(properties or ()),
    )


def _recorder() -> tuple[CallFn, list[tuple[str, dict[str, Any]]]]:
    """Build a call_fn that records each dispatch and echoes it back."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def call(name: str, arguments: dict[str, Any]) -> Any:
        calls.append((name, arguments))
        return name, arguments

    return call, calls


def test_stubs_are_keyed_by_python_name() -> None:
    # Catches: keying stubs by the wire name instead of the python name.
    call, _ = _recorder()
    stubs = build_stubs(
        [_tool("run-tests"), _tool("2sum"), _tool("final_answer")], call
    )
    assert list(stubs) == ["run_tests", "_2sum", "mcp_final_answer"]


def test_stub_dispatches_under_the_wire_name() -> None:
    # Catches: dispatching under the python name instead of the wire name.
    call, calls = _recorder()
    stubs = build_stubs([_tool("run-tests")], call)
    stubs["run_tests"](code="x", test_list=["assert"])
    assert calls == [("run-tests", {"code": "x", "test_list": ["assert"]})]


def test_stub_maps_positionals_onto_declared_params() -> None:
    # Catches: positionals mapped onto the wrong declared parameters.
    call, calls = _recorder()
    stubs = build_stubs(
        [_tool("run-tests", order=("code", "test_list"))], call
    )
    stubs["run_tests"]("x", ["assert"])
    assert calls == [("run-tests", {"code": "x", "test_list": ["assert"]})]


def test_stub_rejects_duplicate_positional_and_keyword_arguments() -> None:
    # Catches: keywords silently overwriting mapped positionals, which
    # the real T08 Worker rejects as a duplicate tool argument.
    call, calls = _recorder()
    stubs = build_stubs(
        [_tool("run-tests", order=("code", "test_list"))], call
    )
    with pytest.raises(TypeError, match="duplicate tool argument: code"):
        stubs["run_tests"]("x", code="y")
    assert calls == []
    with pytest.raises(
        TypeError, match="duplicate tool argument: code, test_list"
    ):
        stubs["run_tests"]("x", "y", code="z", test_list=["q"])
    assert calls == []


def test_stub_keeps_the_valid_mixed_call() -> None:
    # Catches: over-rejecting a positional plus a disjoint keyword.
    call, calls = _recorder()
    stubs = build_stubs(
        [_tool("run-tests", order=("code", "test_list"))], call
    )
    stubs["run_tests"]("x", test_list=["assert"])
    assert calls == [("run-tests", {"code": "x", "test_list": ["assert"]})]


def test_stub_sets_name_and_doc() -> None:
    # Catches: stubs losing their python name or the tool description.
    call, _ = _recorder()
    stubs = build_stubs([_tool("run-tests", "Run the tests.")], call)
    stub = stubs["run_tests"]
    assert stub.__name__ == "run_tests"
    assert stub.__doc__ == "Run the tests."


def test_stub_rejects_extra_positionals() -> None:
    # Catches: extra positionals silently dropped instead of rejected.
    call, calls = _recorder()
    stubs = build_stubs([_tool("run-tests", order=("code",))], call)
    with pytest.raises(TypeError):
        stubs["run_tests"]("x", "y")
    assert calls == []


def test_parameter_names_fall_back_to_schema_order() -> None:
    # Catches: schema-key order ignored when parameter_order is empty.
    both = _tool(
        "pick",
        properties={"b": {"type": "string"}, "a": {"type": "string"}},
        order=(),
    )
    assert parameter_names(both) == ("b", "a")
    bare = _tool("pick")
    assert parameter_names(bare) == ()


def test_empty_tool_list_gives_no_stubs() -> None:
    # Catches: a non-empty mapping returned for an empty tool list.
    call, _ = _recorder()
    assert build_stubs([], call) == {}
