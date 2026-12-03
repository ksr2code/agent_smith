"""Code extraction from model replies (T16, ADR-0004).

Pure functions: no I/O, no network. `extract_code(text)` applies a
priority ladder over the action formats the model fleet emits and
normalizes every tool-call dialect to one executable line,
`result = name(**args)`.

Ladder, first match wins, matches are found inside surrounding prose:

1. closed python-tagged fence (```python / ```python3 / ```py, any
   case, optional spaces after the marker) -> ok; uniformly-indented
   content is dedented (common prefix only, relative structure kept)
2. unclosed python-tagged fence (reply cut mid-block, e.g. by
   max_tokens) -> malformed; the partial code is retained and the
   truncation is reported
3. closed plain fence without a language tag -> ok, dedented the same
   way. Parity rule: a tagged fence's closing line never anchors a
   plain-fence match — the scan steps over whole tagged fences, so
   the first genuine plain fence wins and a lone tagged fence is
   no_block
4. Hermes `<tool_call>` JSON object with "name" and "arguments" ->
   ok; trailing commas OUTSIDE string literals are repaired (the
   repair is string-aware) and every repair is reported
5. Anthropic `<invoke>`/`<parameter>` XML (optional `antml:` prefix
   on the tags, single- or double-quoted names) -> ok; parameter
   values are entity-decoded (html.unescape), then string values that
   are pure integers or floats are coerced to numbers — every
   coercion is reported
6. ReAct `Action:` / `Action Input:` lines -> ok when the Action
   Input parses to a JSON object (dict); the input may span multiple
   lines (the first JSON value wins, trailing prose is ignored); a
   non-dict Action Input is malformed

A fence is a run of three or more backticks; a fence line is a line
that starts (after optional whitespace) with such a run, and the rest
of the line is its info string. Only a
fence line opens or closes a block — a marker in the middle of a
line of code or prose never does. For python-tagged and plain blocks
alike the closer is the first fence line at which the content before
it lexes as complete Python (tokenize: an unterminated string or
bracket, or an indentation error, means "not complete"); if no fence
line does, the first fence line closes the block as before, and a
reply with no fence line after the opening leaves the block
unclosed. The opener's run length is not required of the closing
line: a shorter bare fence line (e.g. three backticks) inside a
block opened with four backticks still closes it, so a bare fence
line cannot appear as literal code outside a string. Earlier plain
or foreign-tagged blocks are skipped whole
(their next fence line is their closer), so they neither hide a
later python-tagged opening nor anchor a plain-fence match.

An empty block (closed, or cut off before any content) is malformed
with no salvageable code in every fence shape. An unclosed XML
`<parameter>` tag is malformed naming the parameter (a parameter
body never spans another parameter opening tag), and an unclosed
`<invoke>` block is malformed. A call name that is not a Python
identifier, or is a Python keyword, is malformed in every tool-call
dialect; so are non-finite numbers (NaN/Infinity) inside the
arguments — every dialect funnels through one shared builder that
applies the name check, then the non-finite check, then the
normalization, so no dialect can forget a check. Repairs are never
silent: each repair or coercion appends a note to `explanation`.
Fences tagged with other languages and other unrecognized shapes
yield `no_block` (nothing to extract).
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

# A fence line: optional leading whitespace, a run of three or more
# backticks, then the info string (the rest of the line). The brace
# quantifier keeps the whole run out of the info string, so a fence
# written with four or more backticks is still recognized.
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
    # Tempered body: a parameter pair's body never spans another
    # parameter opening (or closing) tag.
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
    """Outcome of extracting executable code from a model reply.

    status: "ok" (code holds executable content), "no_block" (no
    recognized block in the text), or "malformed" (a recognized block
    is damaged; code still carries the salvageable content when there
    is any, e.g. a cut-off fence). explanation reports repairs,
    coercions, or the failure reason; it is None when there is nothing
    to report.
    """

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
    """Closed python fence -> ok; unclosed or empty -> malformed.

    The first python-tagged fence line decides: earlier plain or
    foreign-tagged blocks are skipped whole (their next fence line is
    their closer), so they never hide a later python block. If the
    block closes, its content is the code; if the reply ends without
    a fence line, the partial content is kept as malformed (prompts
    demand one block per step, so we never skip ahead to a later
    fence). An empty block in either shape is malformed with no
    salvageable code.
    """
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
    """Closed plain fence -> ok; parity-checked against tagged fences.

    A tagged fence's closing line never anchors a plain-fence match:
    the scan steps over whole tagged fences (opening fence line plus
    its closer) before looking again, so the first GENUINE plain
    fence wins. A lone tagged fence leaves nothing for this step.
    The closer obeys the same fence-line/lexer rule as python blocks.
    """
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
    """Pick the closing fence line for the block opened at `opening`.

    The closer is the first fence line after the opening at which the
    content before it lexes as complete Python — a marker in the
    middle of a code line or a string literal is never a candidate.
    If no candidate lexes complete, the FIRST candidate closes (the
    legacy close-on-first-fence behavior). None means the reply ends
    without any fence line after the opening: the block is unclosed.
    """
    candidates = lines[opening + 1 :]
    content_start = lines[opening][1]
    for candidate in candidates:
        if _lexes_complete(text[content_start : candidate[0]]):
            return candidate
    return candidates[0] if candidates else None


def _lexes_complete(code: str) -> bool:
    """True when `code` tokenizes as a complete Python fragment.

    Tokenization is the bar, not compilation: TokenError (unterminated
    string or bracket) or SyntaxError (covers IndentationError and
    TabError) means the block continues past this fence line.
    """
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
    """Dedent (common prefix only), then strip the outer whitespace.

    dedent removes only the indentation every line shares, so a fence
    nested in a list item extracts as clean top-level code while
    relative structure is preserved. Whitespace-only lines are
    ignored by dedent; an inconsistent tab/space mix falls back to a
    plain strip.
    """
    try:
        return textwrap.dedent(raw).strip()
    except ValueError:
        return raw.strip()


def _repair_trailing_commas(raw: str) -> str:
    """Drop `,` before `}`/`]`, but never inside string literals.

    A small scanner tracks quote state (double or single, with
    backslash-escape awareness); commas are only removed when both the
    comma and the following non-whitespace character sit outside any
    string, so string content survives byte-identically.
    """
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
    """Well-formed repr(), at most 40 characters, ellipsis-marked.

    Truncating the repr could cut an escape sequence in half and
    produce a misleading explanation; truncating the raw string
    FIRST keeps the repr well-formed.
    """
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
    """The one ok-result builder shared by every tool-call dialect.

    Applies, in order: the usable-name check (identifier, not a
    keyword), the non-finite check over the arguments, then the
    normalization — so a dialect cannot forget a check.
    """
    if not _usable_name(name):
        return _reject_name(name)
    if _find_non_finite(arguments):
        return _reject_non_finite()
    return ExtractionResult(
        "ok", _normalize_call(name, arguments), explanation
    )


def _normalize_call(name: str, arguments: dict[str, object]) -> str:
    """Render the one canonical call line shared by every dialect.

    repr() keeps the rendered literal Python-correct (True/False/None,
    escaped newlines), which json.dumps would not guarantee.
    """
    return f"result = {name}(**{arguments!r})"
