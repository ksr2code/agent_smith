"""Tests for the T16 code extractor (agent/extract.py, ADR-0004).

One real-looking sample per action dialect plus the ladder edges the
plan pins down: unclosed fence (reply cut mid-block), Hermes
trailing-comma repair, XML numeric coercion, ReAct dict input, empty
text, fences inside prose, first-fence-wins, and unparseable JSON.
"""

import dataclasses

import pytest

from agent.extract import ExtractionResult, extract_code


def test_extraction_result_is_frozen_dataclass() -> None:
    fields = {f.name for f in dataclasses.fields(ExtractionResult)}
    assert fields == {"status", "code", "explanation"}
    result = ExtractionResult("ok", "print(1)", None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.code = "other"


def test_closed_python_fence() -> None:
    reply = (
        "Thought: I will implement the helper directly.\n"
        "\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "\n"
        "The helper returns the sum of its two arguments."
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "def add(a, b):\n    return a + b"
    assert result.explanation is None


def test_unclosed_python_fence_is_malformed_with_partial() -> None:
    reply = (
        "Thought: sorting the list in place.\n"
        "\n"
        "```python\n"
        "def sort_vals(vals):\n"
        "    vals.sort()\n"
        "    return vals\n"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code == (
        "def sort_vals(vals):\n    vals.sort()\n    return vals"
    )
    assert result.explanation is not None
    assert "cut off" in result.explanation.lower()


def test_plain_fence_without_language_tag() -> None:
    reply = 'Here is the step:\n\n```\nprint("hello", 42)\n```\n\nDone.'
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == 'print("hello", 42)'
    assert result.explanation is None


def test_hermes_tool_call_happy_path() -> None:
    reply = (
        "Thought: run the test suite now.\n"
        "<tool_call>\n"
        '{"name": "run_tests", "arguments": '
        '{"code": "print(sum([1, 2]))", "timeout": 10}}\n'
        "</tool_call>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        "result = run_tests(**{'code': 'print(sum([1, 2]))', 'timeout': 10})"
    )
    assert result.explanation is None


def test_hermes_trailing_comma_is_repaired_and_reported() -> None:
    reply = (
        "<tool_call>\n"
        '{"name": "run_tests", "arguments": '
        '{"code": "print(1)", "timeout": 10,},}\n'
        "</tool_call>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        "result = run_tests(**{'code': 'print(1)', 'timeout': 10})"
    )
    assert result.explanation is not None
    assert "trailing comma" in result.explanation.lower()


def test_anthropic_xml_coerces_numeric_parameters() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="timeout">30</parameter>\n'
        '<parameter name="ratio">1.5</parameter>\n'
        '<parameter name="path">tests/test_math.py</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    expected = (
        "result = run_tests(**{'timeout': 30, 'ratio': 1.5,"
        " 'path': 'tests/test_math.py'})"
    )
    assert result.code == expected
    assert result.explanation is not None
    assert "timeout" in result.explanation
    assert "ratio" in result.explanation
    assert "coerc" in result.explanation.lower()


def test_react_dict_action_input() -> None:
    reply = (
        "Thought: I need to check the sorting helper.\n"
        "Action: run_tests\n"
        'Action Input: {"code": "print([3, 1, 2])", "timeout": 10}'
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        "result = run_tests(**{'code': 'print([3, 1, 2])', 'timeout': 10})"
    )
    assert result.explanation is None


def test_empty_text_yields_no_block() -> None:
    for text in ("", "   \n\t  "):
        result = extract_code(text)
        assert result.status == "no_block"
        assert result.code is None
        assert result.explanation is None


def test_fences_inside_surrounding_prose() -> None:
    reply = (
        "I'll start by setting up the data, then run the check.\n"
        "\n"
        "```python\n"
        "data = [3, 1, 2]\n"
        "print(sorted(data))\n"
        "```\n"
        "\n"
        "The sorted output should be [1, 2, 3]. If it is, I will move"
        " on to the next step."
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "data = [3, 1, 2]\nprint(sorted(data))"


def test_multiple_fences_first_wins() -> None:
    reply = (
        "First step:\n"
        "\n"
        "```python\n"
        "x = 1\n"
        "print(x)\n"
        "```\n"
        "\n"
        "Second step:\n"
        "\n"
        "```python\n"
        "y = 2\n"
        "print(y)\n"
        "```\n"
        "\n"
        "Done."
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "x = 1\nprint(x)"
    assert "y = 2" not in (result.code or "")


def test_unparseable_json_after_repair_is_malformed() -> None:
    reply = (
        "<tool_call>\n"
        '{"name": "run_tests" "arguments": {"code": "print(1)"}}\n'
        "</tool_call>"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "unparseable" in result.explanation.lower()
