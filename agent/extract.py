"""Code extraction from model replies (T16, ADR-0004).

Pure functions: no I/O, no network. `extract_code(text)` applies a
priority ladder over the action formats the model fleet emits and
normalizes every tool-call dialect to one executable line,
`result = name(**args)`.

Ladder, first match wins, matches are found inside surrounding prose:

1. closed ```python fence -> ok
2. unclosed ```python fence (reply cut mid-block, e.g. by max_tokens)
   -> malformed; the partial code is retained and the truncation is
   reported
3. closed plain fence without a language tag -> ok. Parity rule: a
   tagged fence's closing marker never anchors a plain-fence match —
   the scan steps over whole tagged fences, so the first genuine
   plain fence wins and a lone tagged fence is no_block
4. Hermes `<tool_call>` JSON object with "name" and "arguments" -> ok;
   trailing commas are repaired and every repair is reported
5. Anthropic `<invoke>`/`<parameter>` XML -> ok; string parameter
   values that are pure integers or floats are coerced to numbers and
   every coercion is reported
6. ReAct `Action:` / `Action Input:` lines -> ok when the Action Input
   parses to a JSON object (dict); a non-dict Action Input is
   malformed

An empty block (closed, or cut off before any content) is malformed
with no salvageable code in every fence shape. A call name that is
not a Python identifier is malformed in every tool-call dialect.
Repairs are never silent: each repair or coercion appends a note to
`explanation`. Fences tagged with languages other than `python` and
other unrecognized shapes yield `no_block` (nothing to extract).
"""

import json
import re
from dataclasses import dataclass
from typing import Literal

Status = Literal["ok", "no_block", "malformed"]

_PY_OPEN = re.compile(r"```python[ \t]*\r?\n")
_FENCE = re.compile(r"```")
_PLAIN_OPEN = re.compile(r"[ \t]*\r?\n")
_HERMES = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.DOTALL)
_XML_INVOKE = re.compile(
    r"<invoke\s+name=\"([^\"]+)\"\s*>(.*?)</invoke>", re.DOTALL
)
_XML_PARAM = re.compile(
    r"<parameter\s+name=\"([^\"]+)\">(.*?)</parameter>", re.DOTALL
)
_REACT_ACTION = re.compile(r"^Action:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
_REACT_INPUT = re.compile(r"^Action Input:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_INT_LITERAL = re.compile(r"-?\d+")
_FLOAT_LITERAL = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")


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

    The first ```python opening decides: if it closes, its content is
    the code; if the reply ends first, the partial content is kept as
    malformed (prompts demand one block per step, so we never skip
    ahead to a later fence). An empty block in either shape is
    malformed with no salvageable code.
    """
    opening = _PY_OPEN.search(text)
    if opening is None:
        return None
    rest = text[opening.end() :]
    closing = _FENCE.search(rest)
    if closing is not None:
        content = rest[: closing.start()].strip()
        if not content:
            return ExtractionResult(
                "malformed",
                None,
                "python code block is empty; nothing to execute",
            )
        return ExtractionResult("ok", content, None)
    content = rest.strip()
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
        " (reply truncated, e.g. by max_tokens); partial code retained",
    )


def _plain_fence(text: str) -> ExtractionResult | None:
    """Closed plain fence -> ok; parity-checked against tagged fences.

    A tagged fence's closing marker never anchors a plain-fence match:
    the scan steps over whole tagged fences (opening marker through
    closing marker) before looking again, so the first GENUINE plain
    fence wins. A lone tagged fence leaves nothing for this step.
    """
    pos = 0
    while True:
        opening = text.find("```", pos)
        if opening == -1:
            return None
        plain_open = _PLAIN_OPEN.match(text, opening + 3)
        if plain_open is None:
            # Tagged (or inline) marker: skip past this whole fence.
            closing = text.find("```", opening + 3)
            if closing == -1:
                return None
            pos = closing + 3
            continue
        content_start = plain_open.end()
        closing = text.find("```", content_start)
        if closing == -1:
            return None
        content = text[content_start:closing].strip()
        if not content:
            return ExtractionResult(
                "malformed",
                None,
                "fenced code block is empty; nothing to execute",
            )
        return ExtractionResult("ok", content, None)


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
        repaired = _TRAILING_COMMA.sub(r"\1", raw)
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
    if not name.isidentifier():
        return _reject_name(name)
    return ExtractionResult("ok", _normalize_call(name, arguments), note)


def _anthropic_xml(text: str) -> ExtractionResult | None:
    """Anthropic `<invoke>`/`<parameter>` XML with numeric coercion."""
    match = _XML_INVOKE.search(text)
    if match is None:
        return None
    name = match.group(1)
    if not name.isidentifier():
        return _reject_name(name)
    arguments: dict[str, object] = {}
    notes: list[str] = []
    seen: set[str] = set()
    for param_name, raw in _XML_PARAM.findall(match.group(2)):
        if param_name in seen:
            notes.append(
                f"duplicate parameter '{param_name}'; the last value wins"
            )
        seen.add(param_name)
        value, kind = _coerce_number(raw.strip())
        arguments[param_name] = value
        if kind is not None:
            notes.append(
                f"coerced parameter '{param_name}' from string to {kind}"
            )
    explanation = "; ".join(notes) if notes else None
    return ExtractionResult(
        "ok", _normalize_call(name, arguments), explanation
    )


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
    if not name.isidentifier():
        return _reject_name(name)
    try:
        payload = json.loads(action_input.group(1).strip())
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
    return ExtractionResult(
        "ok",
        _normalize_call(name, payload),
        None,
    )


def _short(value: str) -> str:
    """repr(), truncated to 40 characters for explanation messages."""
    shown = repr(value)
    if len(shown) > 40:
        shown = shown[:37] + "..."
    return shown


def _reject_name(name: str) -> ExtractionResult:
    """Malformed result for a call name that is not an identifier."""
    return ExtractionResult(
        "malformed",
        None,
        f"invalid tool name {_short(name)}: not a Python identifier",
    )


def _normalize_call(name: str, arguments: dict[str, object]) -> str:
    """Render the one canonical call line shared by every dialect.

    repr() keeps the rendered literal Python-correct (True/False/None,
    escaped newlines), which json.dumps would not guarantee.
    """
    return f"result = {name}(**{arguments!r})"
