"""Tests for the T16 code extractor (agent/extract.py, ADR-0004).

One real-looking sample per action dialect plus the ladder edges the
plan pins down: unclosed fence (reply cut mid-block), Hermes
trailing-comma repair, XML numeric coercion, ReAct dict input, empty
text, fences inside prose, first-fence-wins, and unparseable JSON.
"""

import ast
import dataclasses
import re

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


def test_tagged_fence_closing_never_anchors_plain_fence() -> None:
    reply = (
        "Here is the data:\n"
        "\n"
        "```json\n"
        '{"records": [1, 2, 3]}\n'
        "```\n"
        "\n"
        "Now the step that runs on it:\n"
        "\n"
        "```\n"
        "total = sum(records)\n"
        "print(total)\n"
        "```\n"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "total = sum(records)\nprint(total)"


def test_lone_tagged_fence_is_no_block() -> None:
    reply = (
        "Here is the parsed payload:\n"
        "\n"
        "```json\n"
        '{"records": [1, 2, 3]}\n'
        "```\n"
        "\n"
        "The records look good, so I will continue."
    )
    result = extract_code(reply)
    assert result.status == "no_block"
    assert result.code is None


def test_empty_closed_python_fence_is_malformed() -> None:
    result = extract_code("```python\n```\n")
    assert result.status == "malformed"
    assert result.code is None
    assert "empty" in result.explanation.lower()


def test_empty_unclosed_python_fence_is_malformed() -> None:
    result = extract_code("```python\n")
    assert result.status == "malformed"
    assert result.code is None
    assert "empty" in result.explanation.lower()
    assert "cut off" in result.explanation.lower()


def test_empty_plain_fence_is_malformed() -> None:
    result = extract_code("```\n```\n")
    assert result.status == "malformed"
    assert result.code is None
    assert "empty" in result.explanation.lower()


def test_react_non_dict_action_input_is_malformed() -> None:
    reply = "Action: run_tests\nAction Input: [1, 2]"
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "JSON object" in result.explanation
    assert "list" in result.explanation


def test_react_missing_line_is_malformed() -> None:
    action_only = "Thought: run the suite.\nAction: run_tests"
    result = extract_code(action_only)
    assert result.status == "malformed"
    assert result.code is None
    assert "Action Input" in result.explanation

    input_only = 'Action Input: {"code": "print(1)"}'
    result = extract_code(input_only)
    assert result.status == "malformed"
    assert result.code is None
    assert "Action" in result.explanation


def test_crlf_fences_parse() -> None:
    py_reply = "Thought:\r\n\r\n```python\r\nprint(1)\r\n```\r\nDone."
    result = extract_code(py_reply)
    assert result.status == "ok"
    assert result.code == "print(1)"

    plain_reply = "Step:\r\n\r\n```\r\nx = 1\r\nprint(x)\r\n```\r\n"
    result = extract_code(plain_reply)
    assert result.status == "ok"
    assert result.code == "x = 1\r\nprint(x)"


def test_hermes_non_dict_payload_is_malformed() -> None:
    reply = "<tool_call>\n[1, 2, 3]\n</tool_call>"
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "arguments" in result.explanation


def test_xml_exponent_coerces_to_float() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="delay">2.5e3</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "result = run_tests(**{'delay': 2500.0})"
    assert result.explanation is not None
    assert "delay" in result.explanation
    assert "float" in result.explanation


def test_react_trailing_period_name_is_malformed() -> None:
    reply = 'Action: run_tests.\nAction Input: {"code": "print(1)"}'
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "'run_tests.'" in result.explanation
    assert "identifier" in result.explanation.lower()


def test_hermes_dotted_name_is_malformed() -> None:
    reply = (
        "<tool_call>\n"
        '{"name": "tools.run", "arguments": {"code": "print(1)"}}\n'
        "</tool_call>"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "'tools.run'" in result.explanation
    assert "identifier" in result.explanation.lower()


def test_xml_duplicate_parameter_is_reported() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="timeout">10</parameter>\n'
        '<parameter name="timeout">20</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "result = run_tests(**{'timeout': 20})"
    assert result.explanation is not None
    assert "timeout" in result.explanation
    assert "duplicate" in result.explanation.lower()


def test_xml_entities_decode_before_coercion() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="code">'
        "if a &lt; b &amp;&amp; c: print(&quot;hi&quot;)"
        "</parameter>\n"
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        "result = run_tests(**{'code': 'if a < b && c: print(\"hi\")'})"
    )


def test_hermes_trailing_comma_repair_is_string_safe() -> None:
    reply = (
        "<tool_call>\n"
        '{"name": "run_tests", "arguments": '
        '{"code": "d = {\'a\': 1,}",},}\n'
        "</tool_call>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == ("result = run_tests(**{'code': \"d = {'a': 1,}\"})")
    assert result.explanation is not None
    assert "trailing comma" in result.explanation.lower()


def test_react_multiline_action_input() -> None:
    reply = (
        "Thought: run the suite.\n"
        "Action: run_tests\n"
        "Action Input: {\n"
        '  "code": "print(1)",\n'
        '  "timeout": 10\n'
        "}\n"
        "Then the observation comes back."
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        "result = run_tests(**{'code': 'print(1)', 'timeout': 10})"
    )
    assert result.explanation is None


def test_indented_python_fence_is_dedented() -> None:
    reply = (
        "Steps:\n"
        "  1. Prepare the helper:\n"
        "  ```python\n"
        "  def double(x):\n"
        "      return x * 2\n"
        "  ```\n"
        "  2. Run it.\n"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "def double(x):\n    return x * 2"


def test_python_tag_capitalized_and_spaced() -> None:
    for opener in ("```Python\n", "```python3\n", "``` python\n"):
        reply = opener + "print(1)\n```\n"
        result = extract_code(reply)
        assert result.status == "ok", opener
        assert result.code == "print(1)", opener


def test_python3_tagged_fence_wins_over_later_plain() -> None:
    reply = (
        "```python3\n"
        "x = 1\n"
        "print(x)\n"
        "```\n"
        "\n"
        "Next, a plain block:\n"
        "\n"
        "```\n"
        "y = 2\n"
        "print(y)\n"
        "```\n"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "x = 1\nprint(x)"
    assert "y = 2" not in (result.code or "")


def test_antml_namespaced_single_quoted_invoke() -> None:
    reply = (
        "<antml:invoke name='run_tests'>\n"
        "<antml:parameter name='timeout'>30</antml:parameter>\n"
        "</antml:invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "result = run_tests(**{'timeout': 30})"
    assert result.explanation is not None
    assert "timeout" in result.explanation


def test_hermes_non_finite_number_is_malformed() -> None:
    reply = (
        "<tool_call>\n"
        '{"name": "run_tests", "arguments": '
        '{"code": "print(1)", "weight": NaN}}\n'
        "</tool_call>"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "non-finite" in result.explanation.lower()


def test_react_keyword_action_name_is_malformed() -> None:
    reply = 'Action: for\nAction Input: {"code": "print(1)"}'
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "'for'" in result.explanation
    assert "keyword" in result.explanation.lower()


def test_xml_plus_signed_numbers_coerce() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="count">+5</parameter>\n'
        '<parameter name="ratio">+1.5</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "result = run_tests(**{'count': 5, 'ratio': 1.5})"
    assert result.explanation is not None
    assert "count" in result.explanation
    assert "ratio" in result.explanation


def test_short_truncation_keeps_repr_well_formed() -> None:
    name = "x" * 35 + "\\" + "y" * 5
    reply = f"Action: {name}\nAction Input: {{}}"
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.explanation is not None
    match = re.search(r"invalid tool name (.*?): not", result.explanation)
    assert match is not None
    shown = match.group(1)
    assert shown.count("\\") % 2 == 0  # no dangling escape
    quoted = shown[: shown.index("'", 1) + 1]  # repr token w/o ellipsis
    parsed = ast.literal_eval(quoted)
    assert name.startswith(parsed)


def test_backticks_in_string_do_not_close_python_block() -> None:
    reply = '```python\nprint("run ``` to see the marker")\n```\n'
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == 'print("run ``` to see the marker")'
    assert result.explanation is None


def test_docstring_with_fence_lines_keeps_full_python_block() -> None:
    reply = (
        "```python\n"
        'example = """\n'
        "Usage:\n"
        "```\n"
        "run the block\n"
        "```\n"
        'End of example."""\n'
        "print(example)\n"
        "```\n"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        'example = """\nUsage:\n```\nrun the block\n```\n'
        'End of example."""\nprint(example)'
    )
    assert result.explanation is None


def test_backticks_in_string_do_not_close_plain_block() -> None:
    reply = '```\nprint("see ``` above")\n```\n'
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == 'print("see ``` above")'
    assert result.explanation is None


def test_truncated_python_block_without_fence_line_is_malformed() -> None:
    reply = (
        "```python\n"
        'note = "fence ``` mid-line is not a closer"\n'
        "def unfinished(\n"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code == (
        'note = "fence ``` mid-line is not a closer"\ndef unfinished('
    )
    assert result.explanation is not None
    assert "cut off" in result.explanation.lower()


def test_inline_fence_in_prose_does_not_interfere() -> None:
    reply = (
        "A fence opens like ```python\n"
        "at the start of a line.\n"
        "\n"
        "```python\n"
        "print(1)\n"
        "```\n"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "print(1)"

    plain = "Use ``` markers like this:\n\n```\nprint(2)\n```\n"
    result = extract_code(plain)
    assert result.status == "ok"
    assert result.code == "print(2)"


def test_xml_overflowing_number_is_malformed() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="delay">1e999</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "non-finite" in result.explanation.lower()


def test_xml_nan_and_inf_strings_stay_strings() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="mode">nan</parameter>\n'
        '<parameter name="limit">inf</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == (
        "result = run_tests(**{'mode': 'nan', 'limit': 'inf'})"
    )
    assert result.explanation is None


def test_xml_unclosed_parameter_is_malformed() -> None:
    reply = (
        '<invoke name="run_tests">\n<parameter name="code">print(1)\n</invoke>'
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "parameter 'code' is missing its closing tag" in (
        result.explanation
    )


def test_xml_unclosed_parameter_captures_nothing() -> None:
    reply = (
        '<invoke name="run_tests">\n'
        '<parameter name="code">print(1)\n'
        '<parameter name="timeout">10</parameter>\n'
        "</invoke>"
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "parameter 'code' is missing its closing tag" in (
        result.explanation
    )


def test_xml_unclosed_invoke_is_malformed() -> None:
    reply = (
        '<invoke name="run_tests">\n<parameter name="timeout">10</parameter>\n'
    )
    result = extract_code(reply)
    assert result.status == "malformed"
    assert result.code is None
    assert result.explanation is not None
    assert "invoke block is missing its closing tag" in (result.explanation)


def test_four_backtick_python_fence() -> None:
    reply = "````python\ndef add(a, b):\n    return a + b\n````\n"
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "def add(a, b):\n    return a + b"
    assert result.explanation is None


def test_four_backtick_plain_fence() -> None:
    reply = '````\nprint("hello", 42)\n````\n'
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == 'print("hello", 42)'
    assert result.explanation is None


def test_four_backtick_fence_with_three_in_string() -> None:
    reply = '````python\ns = """\n```\n"""\nprint(len(s))\n````\n'
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == 's = """\n```\n"""\nprint(len(s))'
    assert result.explanation is None


def test_four_backtick_fence_closes_at_shorter_bare_fence() -> None:
    # Documented limit: a bare three-backtick line inside a block
    # opened with four backticks still closes it.
    reply = "````python\nx = 1\n```\ny = 2\n````\n"
    result = extract_code(reply)
    assert result.status == "ok"
    assert result.code == "x = 1"
    assert result.explanation is None
