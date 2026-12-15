"""Code extraction from model replies (T16, ADR-0004).
Priority ladder over the fleet's action formats (python/plain fences,
Hermes JSON, Anthropic XML, ReAct) -> one executable
`result = name(**args)` line; repairs are never silent.
"""

import html
import io
import json
import keyword
import math
import re
import textwrap
import tokenize
from dataclasses import dataclass
from typing import Literal

Status = Literal["ok", "no_block", "malformed"]

# A fence line: optional whitespace, a run of three or more backticks,
# then the info string. The brace quantifier keeps the whole run out
# of the info string, so 4+-backtick fences are still recognized.
FenceLine = tuple[int, int, str]  # (marker start, line end, info)
_FENCE_LINE = re.compile(r"^[ \t]*`{3,}(.*)$", re.MULTILINE)
_PY_TAG = re.compile(r"python3|python|py", re.IGNORECASE)
_HERMES = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.DOTALL)
_XML_INVOKE = re.compile(
    r"<(?:antml:)?invoke\s+name=[\"']([^\"']+)[\"']\s*>"
    r"(.*?)</(?:antml:)?invoke>",
    re.DOTALL,
)
_XML_INVOKE_OPEN = re.compile(
    r"<(?:antml:)?invoke\s+name=[\"']([^\"']+)[\"']\s*>"
)
_XML_PARAM_OPEN = re.compile(
    r"<(?:antml:)?parameter\s+name=[\"']([^\"']+)[\"']>"
)
_XML_PARAM = re.compile(
    r"<(?:antml:)?parameter\s+name=[\"']([^\"']+)[\"']>"
    # Tempered: a parameter body never spans another parameter tag.
    r"((?:(?!</?(?:antml:)?parameter).)*?)"
    r"</(?:antml:)?parameter>",
    re.DOTALL,
)
_REACT_ACTION = re.compile(r"^Action:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
_REACT_INPUT = re.compile(r"^Action Input:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
_INT_LITERAL = re.compile(r"[+-]?\d+")
_FLOAT_LITERAL = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class ExtractionResult:
    """Extraction outcome; "malformed" keeps salvageable code + a note."""

    status: Status
    code: str | None
    explanation: str | None


def extract_code(text: str) -> ExtractionResult:
    """Run the priority ladder over `text`; first match wins."""
    if not text.strip():
        return ExtractionResult("no_block", None, None)
    fenced = _py_fence(text)
    if fenced is not None:
        return fenced
    plain = _plain_fence(text)
    if plain is not None:
        return plain
    hermes = _hermes_json(text)
    if hermes is not None:
        return hermes
    xml = _anthropic_xml(text)
    if xml is not None:
        return xml
    return _react(text)


def _py_fence(text: str) -> ExtractionResult | None:
    """Closed -> ok; unclosed keeps partial; empty -> malformed."""
    lines = _fence_lines(text)
    i = 0
    while i < len(lines):
        if _info_kind(lines[i][2]) != "python":
            i += 2  # a whole plain/tagged block: opener plus its closer
            continue
        content_start = lines[i][1]
        closer = _select_closer(text, lines, i)
        if closer is None:
            content = text[content_start:].strip()
            if not content:
                return ExtractionResult(
                    "malformed",
                    None,
                    "python code block is empty and was cut off before its"
                    " closing fence (reply truncated, e.g. by max_tokens);"
                    " nothing to execute",
                )
            return ExtractionResult(
                "malformed",
                content,
                "python code block was cut off before its closing fence"
                " (reply truncated, e.g. by max_tokens); partial code"
                " retained",
            )
        content = _clean_block(text[content_start : closer[0]])
        if not content:
            return ExtractionResult(
                "malformed",
                None,
                "python code block is empty; nothing to execute",
            )
        return ExtractionResult("ok", content, None)
    return None


def _plain_fence(text: str) -> ExtractionResult | None:
    """Closed plain fence -> ok; tagged closers never anchor a match."""
    lines = _fence_lines(text)
    i = 0
    while i < len(lines):
        if _info_kind(lines[i][2]) != "plain":
            i += 2  # a whole tagged block: opener plus its closer
            continue
        closer = _select_closer(text, lines, i)
        if closer is None:
            return None
        content = _clean_block(text[lines[i][1] : closer[0]])
        if not content:
            return ExtractionResult(
                "malformed",
                None,
                "fenced code block is empty; nothing to execute",
            )
        return ExtractionResult("ok", content, None)
    return None


def _fence_lines(text: str) -> list[FenceLine]:
    """Every fence line as (marker start, line end, info string)."""
    return [
        (match.start(), match.end(), match.group(1))
        for match in _FENCE_LINE.finditer(text)
    ]


def _info_kind(info: str) -> str:
    """Classify a fence info string: "python", "plain", or "foreign"."""
    tag = info.strip()
    if not tag:
        return "plain"
    if _PY_TAG.fullmatch(tag):
        return "python"
    return "foreign"


def _select_closer(
    text: str,
    lines: list[FenceLine],
    opening: int,
) -> FenceLine | None:
    """Closing fence line: first candidate whose prior content lexes
    complete, else the first candidate; None = unclosed.
    """
    candidates = lines[opening + 1 :]
    content_start = lines[opening][1]
    for candidate in candidates:
        if _lexes_complete(text[content_start : candidate[0]]):
            return candidate
    return candidates[0] if candidates else None


def _lexes_complete(code: str) -> bool:
    """Tokenizes as complete Python — the bar, not compilation."""
    try:
        for _ in tokenize.generate_tokens(io.StringIO(code).readline):
            pass
    except (tokenize.TokenError, SyntaxError):
        return False
    return True


def _hermes_json(text: str) -> ExtractionResult | None:
    """Hermes `<tool_call>` JSON -> normalized call, repairs reported."""
    match = _HERMES.search(text)
    if match is None:
        return None
    raw = match.group(1).strip()
    note = None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        repaired = _repair_trailing_commas(raw)
        try:
            payload = json.loads(repaired)
        except json.JSONDecodeError as err:
            return ExtractionResult(
                "malformed",
                None,
                f"unparseable tool-call JSON: {err}",
            )
        note = "repaired trailing comma(s) in tool-call JSON"
    name = payload.get("name") if isinstance(payload, dict) else None
    arguments = payload.get("arguments") if isinstance(payload, dict) else None
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return ExtractionResult(
            "malformed",
            None,
            'tool-call JSON must hold a string "name" and an object'
            ' "arguments"',
        )
    return _call_result(name, arguments, note)


def _anthropic_xml(text: str) -> ExtractionResult | None:
    """Anthropic `<invoke>`/`<parameter>` XML with numeric coercion."""
    match = _XML_INVOKE.search(text)
    if match is None:
        if _XML_INVOKE_OPEN.search(text):
            return ExtractionResult(
                "malformed",
                None,
                "invoke block is missing its closing tag",
            )
        return None
    name = match.group(1)
    arguments: dict[str, object] = {}
    notes: list[str] = []
    seen: set[str] = set()
    for opening in _XML_PARAM_OPEN.finditer(match.group(2)):
        pair = _XML_PARAM.match(match.group(2), opening.start())
        if pair is None:
            return ExtractionResult(
                "malformed",
                None,
                f"parameter '{opening.group(1)}' is missing its closing tag",
            )
        param_name = pair.group(1)
        if param_name in seen:
            notes.append(
                f"duplicate parameter '{param_name}'; the last value wins"
            )
        seen.add(param_name)
        value, kind = _coerce_number(html.unescape(pair.group(2).strip()))
        arguments[param_name] = value
        if kind is not None:
            notes.append(
                f"coerced parameter '{param_name}' from string to {kind}"
            )
    return _call_result(name, arguments, "; ".join(notes) if notes else None)


def _coerce_number(raw: str) -> tuple[object, str | None]:
    """Coerce a pure int/float string; other values stay strings."""
    if _INT_LITERAL.fullmatch(raw):
        return int(raw), "int"
    if _FLOAT_LITERAL.fullmatch(raw):
        return float(raw), "float"
    return raw, None


def _react(text: str) -> ExtractionResult:
    """ReAct `Action:`/`Action Input:` lines; dict input -> ok."""
    action = _REACT_ACTION.search(text)
    action_input = _REACT_INPUT.search(text)
    if action is None and action_input is None:
        return ExtractionResult("no_block", None, None)
    if action is None or action_input is None:
        missing = "Action" if action is None else "Action Input"
        return ExtractionResult(
            "malformed",
            None,
            f"ReAct block is missing the {missing} line",
        )
    name = action.group(1).strip()
    if not _usable_name(name):
        return _reject_name(name)
    try:
        payload, _end = json.JSONDecoder().raw_decode(
            text, action_input.start(1)
        )
    except json.JSONDecodeError as err:
        return ExtractionResult(
            "malformed",
            None,
            f"Action Input is not parseable as a JSON object: {err}",
        )
    if not isinstance(payload, dict):
        return ExtractionResult(
            "malformed",
            None,
            "Action Input must be a JSON object of keyword arguments,"
            f" got {type(payload).__name__}",
        )
    return _call_result(name, payload, None)


def _clean_block(raw: str) -> str:
    """Dedent (shared prefix only), then strip the outer whitespace."""
    try:
        return textwrap.dedent(raw).strip()
    except ValueError:
        return raw.strip()


def _repair_trailing_commas(raw: str) -> str:
    """Drop `,` before `}`/`]` only outside string literals."""
    chars: list[str] = []
    i = 0
    n = len(raw)
    quote: str | None = None
    escaped = False
    while i < n:
        ch = raw[i]
        if quote is not None:
            chars.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            chars.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and raw[j] in " \t\r\n":
                j += 1
            if j < n and raw[j] in "}]":
                i += 1  # trailing comma outside a string: drop it
                continue
        chars.append(ch)
        i += 1
    return "".join(chars)


def _find_non_finite(value: object) -> bool:
    """True when a float anywhere in `value` is NaN or ±Infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        return True
    if isinstance(value, list):
        return any(_find_non_finite(item) for item in value)
    if isinstance(value, dict):
        return any(_find_non_finite(item) for item in value.values())
    return False


def _usable_name(name: str) -> bool:
    """A call name must be a Python identifier and not a keyword."""
    return name.isidentifier() and not keyword.iskeyword(name)


def _reject_non_finite() -> ExtractionResult:
    """Malformed result for NaN/Infinity argument values."""
    return ExtractionResult(
        "malformed",
        None,
        "arguments contain a non-finite number (NaN/Infinity);"
        " the normalized call line would raise NameError",
    )


def _short(value: str) -> str:
    """Truncate the raw string before repr() so escapes stay well-formed."""
    if len(repr(value)) <= 37:
        return repr(value)
    cut = len(value)
    while cut > 0:
        shown = repr(value[:cut])
        if len(shown) <= 37:
            return shown + "..."
        cut -= 1
    return "..."


def _reject_name(name: str) -> ExtractionResult:
    """Malformed result for a name we cannot emit as executable code."""
    if keyword.iskeyword(name):
        reason = "not a usable identifier (keyword)"
    else:
        reason = "not a Python identifier"
    return ExtractionResult(
        "malformed",
        None,
        f"invalid tool name {_short(name)}: {reason}",
    )


def _call_result(
    name: str,
    arguments: dict[str, object],
    explanation: str | None,
) -> ExtractionResult:
    """Shared ok-builder: name, non-finite, normalize checks in order."""
    if not _usable_name(name):
        return _reject_name(name)
    if _find_non_finite(arguments):
        return _reject_non_finite()
    return ExtractionResult(
        "ok", _normalize_call(name, arguments), explanation
    )


def _normalize_call(name: str, arguments: dict[str, object]) -> str:
    """Render the canonical call line: repr() keeps literals
    Python-correct (True/False/None, escaped newlines).
    """
    return f"result = {name}(**{arguments!r})"
