"""Tests for tool-result formatting (T13): never raises, ordered text
+ placeholders, exactly-once error prefix, cap-aware truncation.
"""

import json

from mcp.types import (
    AudioContent,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from mcp_client.formatting import format_tool_result


def _result(
    *content: object,
    structured: dict | None = None,
    error: bool = False,
) -> CallToolResult:
    return CallToolResult(
        content=list(content), structuredContent=structured, isError=error
    )


def test_error_result_gets_prefix() -> None:
    # Catches: a failed tool result surfacing without the error mark.
    out = format_tool_result(
        _result(TextContent(type="text", text="boom"), error=True), cap=None
    )
    assert out == "[TOOL ERROR] boom"


def test_multi_text_blocks_join_in_order() -> None:
    # Catches: reordered or dropped text blocks.
    out = format_tool_result(
        _result(
            TextContent(type="text", text="a"),
            TextContent(type="text", text="b"),
            TextContent(type="text", text="c"),
        ),
        cap=None,
    )
    assert out == "a\nb\nc"


def test_non_text_blocks_become_placeholders() -> None:
    # Catches: raw blocks or wrong type tags leaking to the model.
    assert (
        format_tool_result(
            _result(
                ImageContent(type="image", data="Zml6", mimeType="image/png")
            ),
            cap=None,
        )
        == "[image]"
    )
    assert (
        format_tool_result(
            _result(
                AudioContent(type="audio", data="Zml6", mimeType="audio/wav")
            ),
            cap=None,
        )
        == "[audio]"
    )
    assert (
        format_tool_result(
            _result(
                ResourceLink(
                    type="resource_link", uri="file:///tmp/x", name="x"
                )
            ),
            cap=None,
        )
        == "[resource_link]"
    )
    assert (
        format_tool_result(
            _result(
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri="file:///tmp/x",
                        mimeType="text/plain",
                        text="hi",
                    ),
                )
            ),
            cap=None,
        )
        == "[resource]"
    )


def test_mixed_content_keeps_original_order() -> None:
    # Catches: placeholders separating from their position in the body.
    out = format_tool_result(
        _result(
            TextContent(type="text", text="one"),
            ImageContent(type="image", data="Zml6", mimeType="image/png"),
            TextContent(type="text", text="two"),
        ),
        cap=None,
    )
    assert out == "one\n[image]\ntwo"


def test_empty_body_falls_back_to_structured() -> None:
    # Catches: empty results rendering as empty instead of structured.
    assert format_tool_result(_result(structured={"x": 1}), cap=None) == (
        json.dumps({"x": 1})
    )
    assert format_tool_result(_result(), cap=None) == "{}"
    assert format_tool_result(
        _result(TextContent(type="text", text=""), structured={"x": 1}),
        cap=None,
    ) == json.dumps({"x": 1})
    two_empty = _result(
        TextContent(type="text", text=""),
        TextContent(type="text", text=""),
        structured={"x": 1},
    )
    assert format_tool_result(two_empty, cap=None) == json.dumps({"x": 1})
    assert format_tool_result(
        _result(
            TextContent(type="text", text=""),
            TextContent(type="text", text=""),
            structured={"x": 1},
            error=True,
        ),
        cap=None,
    ) == "[TOOL ERROR] " + json.dumps({"x": 1})


def test_whitespace_only_block_is_kept() -> None:
    # Catches: a tool's whitespace answer replaced by structured data.
    out = format_tool_result(
        _result(TextContent(type="text", text=" "), structured={"x": 1}),
        cap=None,
    )
    assert out == " "


def test_default_cap_keeps_head_inside_cap() -> None:
    # Catches: tail-keeping or a note that overflows the cap.
    huge = "x" * 50_000
    uncapped = format_tool_result(
        _result(TextContent(type="text", text=huge)), cap=None
    )
    out = format_tool_result(_result(TextContent(type="text", text=huge)))
    assert len(out) <= 8_000
    head, _sep, last_line = out.rpartition("\n")
    assert last_line.startswith("[truncated ") and last_line.endswith(
        " chars]"
    )
    dropped = int(last_line[len("[truncated ") : -len(" chars]")])
    kept_len = len(head)
    assert dropped == len(uncapped) - kept_len
    assert out[:kept_len] == uncapped[:kept_len]


def test_cap_none_returns_the_whole_text() -> None:
    # Catches: truncation of guest-fed values (an unappliable patch).
    huge = "y" * 50_000
    out = format_tool_result(
        _result(TextContent(type="text", text=huge)), cap=None
    )
    assert out == huge


def test_small_custom_cap() -> None:
    # Catches: the cap ignored or exceeded for custom values.
    out = format_tool_result(
        _result(TextContent(type="text", text="z" * 5_000)), cap=100
    )
    assert len(out) <= 100
    assert out.rpartition("\n")[2].startswith("[truncated ")


def test_degenerate_cap_stays_bounded() -> None:
    # Catches: a cap too small for the note raising or overrunning.
    out = format_tool_result(
        _result(TextContent(type="text", text="w" * 5_000)), cap=5
    )
    assert len(out) <= 5


def test_error_prefix_appears_exactly_once() -> None:
    # Catches: double prefixing when the server echoes the convention.
    out = format_tool_result(
        _result(
            TextContent(type="text", text="[TOOL ERROR] already marked"),
            error=True,
        ),
        cap=None,
    )
    assert out == "[TOOL ERROR] already marked"


def test_unserializable_structured_never_raises() -> None:
    # Catches: the formatter crashing on odd structured content.
    assert format_tool_result(_result(structured={"s": {1, 2}})) == "{}"
    assert (
        format_tool_result(_result(structured={"s": {1, 2}}, error=True))
        == "[TOOL ERROR] {}"
    )


def test_error_with_nothing_else() -> None:
    # Catches: an empty failed result rendering as an empty string.
    out = format_tool_result(_result(error=True))
    assert out == "[TOOL ERROR] {}"


def test_negative_cap_returns_empty() -> None:
    # Catches: a negative cap returning more than it allows.
    out = format_tool_result(
        _result(TextContent(type="text", text="abc")), cap=-1
    )
    assert out == ""


def test_zero_cap_returns_empty() -> None:
    # Catches: a zero cap emitting content or crashing.
    out = format_tool_result(
        _result(TextContent(type="text", text="abc")), cap=0
    )
    assert out == ""


def test_deep_structured_never_raises() -> None:
    # Catches: RecursionError escaping the never-raises guard.
    deep: dict = {}
    node = deep
    for _ in range(2000):
        node["n"] = {}
        node = node["n"]
    assert format_tool_result(_result(structured=deep)) == "{}"


def test_error_mark_survives_truncation() -> None:
    # Catches: truncation dropping the error mark or the note.
    huge = "e" * 50_000
    out = format_tool_result(
        _result(TextContent(type="text", text=huge), error=True)
    )
    assert out.startswith("[TOOL ERROR] ")
    assert len(out) <= 8_000
    assert out.rpartition("\n")[2].startswith("[truncated ")
