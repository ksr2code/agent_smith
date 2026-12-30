"""Tests for the T15 LLM client (ADR-0006): rotation, fallback,
pacing, honest usage parsing. MockTransport + recorded sleeps only.
"""

import json
from pathlib import Path

import httpx
import pytest

from llm import KeyRing, LLMClient, LLMError, sanity_check_usage
from llm.client import LLMDeadlineExceeded, _parse_env_file

_A_URL = "https://a.example/v1"
_B_URL = "https://b.example/v1"


def _models_ab() -> dict:
    """Two providers x two keys each; canonical 'zephyr' on both."""
    return {
        "providers": [
            {
                "name": "prov_a",
                "api_url": _A_URL,
                "keys_env": ["T15_KEY_A1", "T15_KEY_A2"],
            },
            {
                "name": "prov_b",
                "api_url": _B_URL,
                "keys_env": ["T15_KEY_B1", "T15_KEY_B2"],
            },
        ],
        "models": [
            {
                "canonical": "zephyr",
                "providers": {
                    "prov_a": "a/zephyr-free",
                    "prov_b": "b/zephyr-free",
                },
            }
        ],
        "limits": {"mbpp": {"max_iterations": 10}},
    }


def _models_a() -> dict:
    """Single provider — the 'last provider' for reset semantics."""
    return {
        "providers": [
            {
                "name": "prov_a",
                "api_url": _A_URL,
                "keys_env": ["T15_KEY_A1", "T15_KEY_A2"],
            }
        ],
        "models": [
            {"canonical": "zephyr", "providers": {"prov_a": "a/zephyr-free"}}
        ],
        "limits": {},
    }


class _Scripted:
    """Scripted outcomes per request; records auth headers, bodies, sleeps."""

    def __init__(self) -> None:
        self.script: list[tuple] = []
        self.auths: list[str | None] = []
        self.bodies: list[dict] = []
        self.sleeps: list[float] = []

    def add(self, code: int, body: dict) -> None:
        self.script.append(("json", code, body))

    def add_error(self, exc: Exception) -> None:
        self.script.append(("error", exc))

    def __call__(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.auths.append(request.headers.get("authorization"))
        self.bodies.append(json.loads(request.content))
        kind, *rest = self.script.pop(0)
        if kind == "error":
            raise rest[0]
        code, body = rest
        return httpx.Response(code, json=body)


def _reply(
    content: str | None = "hi",
    usage: dict | None = None,
    finish: str | None = "stop",
) -> dict:
    message = {"role": "assistant", "content": content}
    body: dict = {"choices": [{"message": message, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return body


def _client(
    scripted: _Scripted,
    models: dict,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str | None],
    **kwargs: object,
) -> LLMClient:
    defaults = {
        "T15_KEY_A1": "sk-a1",
        "T15_KEY_A2": "sk-a2",
        "T15_KEY_B1": "sk-b1",
        "T15_KEY_B2": "sk-b2",
    }
    merged = {**defaults, **env}
    for name, value in merged.items():
        if value is None:  # explicit None = leave unset (zero-key case)
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    return LLMClient(
        models,
        transport=httpx.MockTransport(scripted.handler),
        sleep=scripted,
        **kwargs,  # type: ignore[arg-type]
    )


class _FakeClock:
    """Manual monotonic clock: recorded sleeps do NOT advance it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


_MESSAGES = [{"role": "user", "content": "hello"}]


def test_chat_endpoint_is_base_plus_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: posting to the bare base url (endpoint must append
    # /chat/completions).
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json=_reply())

    scripted = _Scripted()
    scripted.handler = handler  # type: ignore[method-assign]
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    client.generate(_MESSAGES, "zephyr")
    assert seen == ["/v1/chat/completions"]


def test_success_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    # Discriminates: dropped fields, invented retries, usage_raw lost,
    # or the provider alias reported as model_name.
    usage = {"prompt_tokens": 100, "completion_tokens": 50}
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "hi"
    assert resp.input_tokens == 100
    assert resp.output_tokens == 50
    assert resp.finish_reason == "stop"
    assert resp.retries == 0
    assert resp.api_url == _A_URL
    assert resp.model_name == "zephyr"
    assert resp.request_time_ms >= 0.0
    assert resp.usage_raw == usage


def test_429_rotates_to_next_key_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: retrying the throttled key or sleeping on rotation.
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.retries == 1
    assert scripted.auths == ["Bearer sk-a1", "Bearer sk-a2"]
    assert scripted.sleeps == []


def test_all_keys_429_falls_through_to_next_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: staying on the exhausted provider or leaking the
    # alias into model_name; api_url must be the endpoint actually used.
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.model_name == "zephyr"
    assert resp.api_url == _B_URL
    assert resp.text == "hi"
    assert resp.retries == 2
    assert scripted.bodies[-1]["model"] == "b/zephyr-free"
    assert scripted.sleeps == []


def test_last_provider_rate_limited_resets_and_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: giving up although per-minute windows reopen.
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "hi"
    assert resp.retries == 2
    assert scripted.sleeps == [1.0]  # backoff_s, not pacing
    assert client.rings["prov_a"].next_key() is not None


def test_reset_retry_exhausted_raises_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    for _ in range(3):
        scripted.add(429, {"error": {"message": "rate limited"}})
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError, match="HTTP 429: rate limited"):
        client.generate(_MESSAGES, "zephyr")
    assert len(scripted.auths) == 3  # one reset round only


def test_auth_rejection_exhausts_key_permanently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: reusing a 401'd key on the next generate call.
    scripted = _Scripted()
    clock = _FakeClock()
    scripted.add(401, {"error": {"message": "bad key"}})
    scripted.add(200, _reply())
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
        clock=clock,
    )
    first = client.generate(_MESSAGES, "zephyr")
    second = client.generate(_MESSAGES, "zephyr")
    assert first.retries == 1
    assert scripted.auths[:2] == ["Bearer sk-a1", "Bearer sk-a2"]
    assert scripted.auths[2] == "Bearer sk-a2"  # sk-a1 never retried
    assert second.text == "hi"
    assert scripted.sleeps == [4.0]  # pacing between calls only


@pytest.mark.parametrize("code", [402, 403])
def test_other_auth_rejections_exhaust_key(
    code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    scripted.add(code, {"error": {"message": "denied"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.auths[0] == "Bearer sk-a1"
    assert scripted.auths[1] == "Bearer sk-a2"
    assert resp.text == "hi"


def test_server_error_backs_off_same_key_exponentially(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: rotating keys on a 5xx or a flat retry interval.
    scripted = _Scripted()
    scripted.add(500, {"error": {"message": "overloaded"}})
    scripted.add(500, {"error": {"message": "overloaded"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.auths == ["Bearer sk-a1"] * 3
    assert scripted.sleeps == [1.0, 2.0]
    assert resp.retries == 2


def test_transport_error_backs_off_same_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    scripted.add_error(httpx.ConnectError("boom"))
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.auths == ["Bearer sk-a1"] * 2
    assert scripted.sleeps == [1.0]
    assert resp.retries == 1


def test_transient_openrouter_400_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: failing fast on a transient upstream 400 (the
    # identical payload succeeds on retry).
    scripted = _Scripted()
    scripted.add(400, {"error": {"message": "Provider returned error"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "hi"
    assert resp.retries == 1
    assert scripted.auths == ["Bearer sk-a1"] * 2  # same key
    assert scripted.sleeps == [1.0]  # backoff_s, not pacing


def test_real_400_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    # Discriminates: retrying a genuine payload error — must raise at
    # once, no sleeps, no second attempt.
    scripted = _Scripted()
    scripted.add(400, {"error": {"message": "invalid model"}})
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError, match="invalid model"):
        client.generate(_MESSAGES, "zephyr")
    assert scripted.sleeps == []
    assert len(scripted.auths) == 1


def test_transient_openrouter_400_ladder_yields_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an endless transient-400 stream wedging one key —
    # the cap yields it and the ring's second key serves the success.
    scripted = _Scripted()
    for _ in range(6):
        scripted.add(400, {"error": {"message": "Provider returned error"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert scripted.auths == ["Bearer sk-a1"] * 6 + ["Bearer sk-a2"]
    assert resp.text == "hi"
    assert resp.retries == 6


def test_persistent_server_errors_yield_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an infinite 5xx retry loop — the cap yields the key.
    scripted = _Scripted()
    for _ in range(6):
        scripted.add(500, {"error": {"message": "down"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.auths == ["Bearer sk-a1"] * 6 + ["Bearer sk-a2"]
    assert scripted.sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert resp.retries == 6


def test_other_4xx_raises_llm_error_with_provider_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    scripted.add(400, {"error": {"message": "bad request body"}})
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError, match="bad request body") as excinfo:
        client.generate(_MESSAGES, "zephyr")
    assert "sk-a1" not in str(excinfo.value)  # never leak key material
    assert len(scripted.auths) == 1  # not retryable — fail loudly


def test_malformed_choices_payload_raises_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a non-object choices[0] crashing with AttributeError.
    scripted = _Scripted()
    scripted.add(200, {"choices": ["garbage"]})
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError, match="malformed"):
        client.generate(_MESSAGES, "zephyr")


def test_root_models_json_schema_is_loadable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Discriminates: a malformed root models.json breaking startup.
    # chdir away from any developer .env so keys are truly unset.
    monkeypatch.chdir(tmp_path)
    root_config = Path(__file__).resolve().parent.parent / "models.json"
    with pytest.warns(UserWarning):
        client = LLMClient(root_config, sleep=lambda _s: None)
    try:
        assert set(client.rings) == {
            "openrouter",
            "groq",
            "google",
            "nvidia",
        }
        groq = next(p for p in client._providers if p.name == "groq")
        assert groq.models["gpt-oss-120b"] == "openai/gpt-oss-120b"
        with pytest.raises(LLMError, match="no API keys resolved"):
            client.generate(_MESSAGES, "gpt-oss-120b")
    finally:
        client.close()  # real httpx.Client — close deterministically


def test_root_models_json_limits_are_subject_contract() -> None:
    # Discriminates: placeholder values drifting into the contract
    # limits blocks (pinned field-exact; T18/T19 read them verbatim).
    config = json.loads(
        (Path(__file__).resolve().parent.parent / "models.json").read_text(
            encoding="utf-8"
        )
    )
    assert config["limits"]["mbpp"] == {
        "max_iterations": 10,
        "max_input_tokens": 6000,
        "max_output_tokens": 1500,
        "max_time_seconds": 120.0,
    }
    assert config["limits"]["swebench"] == {
        "max_iterations": 30,
        "max_input_tokens": 300000,
        "max_output_tokens": 10000,
        "max_time_seconds": 900.0,
    }


def test_models_json_loaded_from_file_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Discriminates: the str/Path loading branch of models_json.
    models_file = tmp_path / "models.json"
    models_file.write_text(json.dumps(_models_ab()), encoding="utf-8")
    scripted = _Scripted()
    scripted.add(200, _reply())
    client = _client(
        scripted,
        str(models_file),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.api_url == _A_URL
    scripted = _Scripted()  # also the Path form
    scripted.add(200, _reply())
    client = _client(
        scripted,
        models_file,
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    assert client.generate(_MESSAGES, "zephyr").text == "hi"


def test_stop_and_max_tokens_reach_the_request_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    scripted.add(200, _reply())
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    client.generate(_MESSAGES, "zephyr")
    client.generate(
        _MESSAGES,
        "zephyr",
        stop=["\nObservation:"],
        max_tokens=700,
    )
    assert scripted.bodies[0]["model"] == "a/zephyr-free"
    assert "stop" not in scripted.bodies[0]
    assert "max_tokens" not in scripted.bodies[0]
    assert scripted.bodies[1]["stop"] == ["\nObservation:"]
    assert scripted.bodies[1]["max_tokens"] == 700


def test_reasoning_tokens_are_never_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: summing reasoning-token detail fields into the
    # top-level counts (details are subsets of completion_tokens).
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 20},
        "completion_tokens_details": {"reasoning_tokens": 30},
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 100
    assert resp.output_tokens == 50


def test_null_content_is_empty_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    scripted.add(200, _reply(content=None, finish="length"))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == ""
    assert resp.finish_reason == "length"


def test_missing_usage_is_estimated_and_marked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: zeros silently swallowed as real usage (must be
    # chars/4 AND flagged in usage_raw).
    scripted = _Scripted()
    scripted.add(200, _reply(content="abcdefgh"))  # no usage block
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == len(json.dumps(_MESSAGES)) // 4
    assert resp.output_tokens == len("abcdefgh") // 4
    assert resp.usage_raw["estimated"] is True


def test_empty_usage_dict_takes_whole_estimate_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an empty usage dict slipping into the partial
    # path (it must behave exactly like an absent block).
    scripted = _Scripted()
    scripted.add(200, _reply(content="abcdefgh", usage={}))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == len(json.dumps(_MESSAGES)) // 4
    assert resp.output_tokens == len("abcdefgh") // 4
    assert resp.usage_raw == {
        "estimated": True,
        "input_chars": len(json.dumps(_MESSAGES)),
        "output_chars": 8,
    }


def test_partial_usage_missing_prompt_tokens_is_estimated_and_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a usage block missing prompt_tokens silently
    # yielding a 0 input count (must be estimated + flagged; present
    # counts stay verbatim).
    usage = {"completion_tokens": 50}
    scripted = _Scripted()
    scripted.add(200, _reply(content="abcdefgh", usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == len(json.dumps(_MESSAGES)) // 4
    assert resp.output_tokens == 50
    assert resp.usage_raw == {
        "completion_tokens": 50,
        "estimated_fields": ["prompt_tokens"],
    }


def test_partial_usage_missing_completion_tokens_is_estimated_and_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the mirror case — missing completion_tokens
    # estimated while the prompt count stays verbatim.
    usage = {"prompt_tokens": 100}
    scripted = _Scripted()
    scripted.add(200, _reply(content="abcdefgh", usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 100
    assert resp.output_tokens == len("abcdefgh") // 4
    assert resp.usage_raw == {
        "prompt_tokens": 100,
        "estimated_fields": ["completion_tokens"],
    }


def test_partial_usage_present_values_stay_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: estimating over a PRESENT count — a literal 0
    # with visible text is genuine under-reporting the sanity check
    # must keep catching.
    usage = {"prompt_tokens": 0, "completion_tokens": "12"}
    scripted = _Scripted()
    scripted.add(200, _reply(content="abcdefgh", usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 0
    assert resp.output_tokens == 12
    assert "estimated_fields" not in resp.usage_raw
    assert resp.usage_raw == {"prompt_tokens": 0, "completion_tokens": "12"}
    # A reported 0 with visible text still fires the divergence note.
    assert sanity_check_usage(resp.text, resp) is not None


def test_partial_usage_explicit_none_counts_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: treating an explicit null count as present (None
    # is MISSING — both counts estimated and flagged).
    usage = {"prompt_tokens": None, "completion_tokens": None}
    scripted = _Scripted()
    scripted.add(200, _reply(content="abcdefgh", usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == len(json.dumps(_MESSAGES)) // 4
    assert resp.output_tokens == len("abcdefgh") // 4
    assert resp.usage_raw == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "estimated_fields": ["prompt_tokens", "completion_tokens"],
    }


@pytest.mark.parametrize(
    ("bad_field", "bad_value"),
    [("prompt_tokens", "abc"), ("completion_tokens", "")],
)
def test_garbage_usage_count_raises_llm_error(
    bad_field: str,
    bad_value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an unparseable count escaping as a raw ValueError
    # (or silently zeroing) — must be an LLMError naming provider +
    # field.
    usage = {"prompt_tokens": 7, "completion_tokens": 9}
    usage[bad_field] = bad_value
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError, match=f"unparseable {bad_field}") as exc:
        client.generate(_MESSAGES, "zephyr")
    assert "prov_a" in str(exc.value)  # provider named
    assert len(scripted.auths) == 1  # parse failures never retry


def test_pacing_between_generate_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: hammering the free tier; first call never sleeps.
    scripted = _Scripted()
    clock = _FakeClock()
    scripted.add(200, _reply())
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    client.generate(_MESSAGES, "zephyr")
    assert scripted.sleeps == []  # first request: no pacing
    client.generate(_MESSAGES, "zephyr")
    assert scripted.sleeps == [4.0]  # zero elapsed → full interval


def test_pacing_sleeps_only_the_remainder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a full-interval sleep on top of elapsed wall time.
    scripted = _Scripted()
    clock = _FakeClock()
    scripted.add(200, _reply())
    scripted.add(200, _reply())
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    client.generate(_MESSAGES, "zephyr")
    clock.advance(1.0)  # 1 s of the 4 s window already elapsed
    client.generate(_MESSAGES, "zephyr")
    assert scripted.sleeps == [3.0]  # remainder only
    clock.advance(100.0)  # far apart — window fully elapsed
    client.generate(_MESSAGES, "zephyr")
    assert scripted.sleeps == [3.0]  # no further sleep


def test_past_deadline_raises_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: firing HTTP after the budget already ran out (the
    # pre-attempt check must refuse before the first request).
    scripted = _Scripted()
    scripted.add(200, _reply())  # must never be consumed
    clock = _FakeClock()
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    with pytest.raises(LLMDeadlineExceeded) as excinfo:
        client.generate(_MESSAGES, "zephyr", deadline=clock.now - 10.0)
    assert isinstance(excinfo.value, LLMError)
    assert "zephyr" in str(excinfo.value)  # model named for the caller
    assert scripted.auths == []  # no HTTP at all


def test_entry_pacing_sleep_capped_to_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the entry pacing sleep ignoring a deadline (a 4 s
    # pace against a 1.5 s remainder must sleep 1.5 s).
    scripted = _Scripted()
    clock = _FakeClock()
    scripted.add(200, _reply())
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    client.generate(_MESSAGES, "zephyr", deadline=None)  # default form
    client.generate(_MESSAGES, "zephyr", deadline=clock.now + 1.5)
    assert scripted.sleeps == [1.5]  # min(4.0 interval, 1.5 remaining)


def test_entry_pacing_past_deadline_raises_before_sleeping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: sleeping the full pacing interval after the
    # budget expired (remaining <= 0 must raise before any sleep).
    scripted = _Scripted()
    clock = _FakeClock()
    scripted.add(200, _reply())
    scripted.add(200, _reply())  # must never be consumed
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    client.generate(_MESSAGES, "zephyr")
    with pytest.raises(LLMDeadlineExceeded):
        client.generate(_MESSAGES, "zephyr", deadline=clock.now - 1.0)
    assert scripted.sleeps == []  # raised before sleeping


def test_backoff_sleep_capped_to_deadline_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a 5xx backoff step sleeping its full ladder value
    # past the deadline (must cap to the remainder).
    scripted = _Scripted()
    clock = _FakeClock()
    scripted.add(500, {"error": {"message": "overloaded"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    resp = client.generate(_MESSAGES, "zephyr", deadline=clock.now + 0.5)
    assert scripted.sleeps == [0.5]  # min(1.0 ladder, 0.5 remaining)
    assert resp.retries == 1


def test_reset_retry_capped_and_refused_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the reset path ignoring the deadline — its wait
    # caps to the remaining budget and the final pre-attempt check
    # refuses the request once that budget is gone.
    scripted = _Scripted()
    clock = _FakeClock()
    for _ in range(3):
        scripted.add(429, {"error": {"message": "rate limited"}})
    monkeypatch.setenv("T15_KEY_A1", "sk-a1")
    monkeypatch.setenv("T15_KEY_A2", "sk-a2")

    def sleep_and_advance(seconds: float) -> None:
        scripted.sleeps.append(seconds)
        clock.advance(seconds)  # the wait elapses into the deadline

    client = LLMClient(
        _models_a(),
        transport=httpx.MockTransport(scripted.handler),
        sleep=sleep_and_advance,
        clock=clock,
    )
    with pytest.raises(LLMDeadlineExceeded):
        client.generate(_MESSAGES, "zephyr", deadline=clock.now + 0.5)
    assert scripted.sleeps == [0.5]  # min(1.0 reset wait, 0.5 left)
    assert len(scripted.auths) == 2  # reset attempt never fired


def test_readtimeout_at_deadline_raises_deadline_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an in-flight capped request dying with ReadTimeout
    # at the deadline and the ladder retrying — the next decision point
    # must convert it (and the wait must never go negative).
    scripted = _Scripted()
    clock = _FakeClock()
    reads = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal reads
        reads += 1
        clock.advance(120.0)  # the blocked read eats the whole budget
        raise httpx.ReadTimeout("read timed out")

    scripted.handler = handler  # type: ignore[method-assign]
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    with pytest.raises(LLMDeadlineExceeded) as excinfo:
        client.generate(_MESSAGES, "zephyr", deadline=clock.now + 110.0)
    assert isinstance(excinfo.value, LLMError)
    assert "transport error" in str(excinfo.value)  # honest last cause
    assert reads == 1  # one blocked read, no retry loop
    assert scripted.sleeps == [0.0]  # capped at the floor, not < 0


def test_attempt_timeout_helper_math(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the attempt timeout ignoring the deadline (must
    # be the standing 110/10 config, or min(stage, remaining)).
    scripted = _Scripted()
    clock = _FakeClock()
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    assert client._attempt_timeout(None) is client.timeout
    capped = client._attempt_timeout(clock.now + 30.0)
    assert capped.read == 30.0  # min(110.0, remaining)
    assert capped.connect == 10.0  # min(10.0, remaining)
    tight = client._attempt_timeout(clock.now + 5.0)
    assert tight.read == 5.0
    assert tight.connect == 5.0
    # Boundary: a remainder of exactly zero is already too late.
    with pytest.raises(LLMDeadlineExceeded):
        client._attempt_timeout(clock.now)


def test_attempt_timeout_past_deadline_raises_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a zero/negative httpx.Timeout when the budget ran
    # out in the gate->HTTP window (must raise LLMDeadlineExceeded
    # inside _post's try, so pacing still records the exchange).
    scripted = _Scripted()
    clock = _FakeClock()
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=clock,
    )
    with pytest.raises(LLMDeadlineExceeded):
        client._attempt_timeout(clock.now - 0.5)


def test_model_entry_order_sets_primary_and_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: chain order taken from the top-level providers
    # list instead of the model entry's own providers mapping (first
    # listed there = primary).
    models = {
        "providers": [
            {
                "name": "backup_first",
                "api_url": _B_URL,
                "keys_env": ["T15_KEY_B1", "T15_KEY_B2"],
            },
            {
                "name": "primary_later",
                "api_url": _A_URL,
                "keys_env": ["T15_KEY_A1", "T15_KEY_A2"],
            },
        ],
        "models": [
            {
                "canonical": "zephyr",
                "providers": {
                    "primary_later": "a/zephyr-free",
                    "backup_first": "b/zephyr-free",
                },
            }
        ],
        "limits": {},
    }
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        models,
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
    )
    resp = client.generate(_MESSAGES, "zephyr")
    # Both primary keys 429 before the backup provider serves.
    assert scripted.auths == [
        "Bearer sk-a1",
        "Bearer sk-a2",
        "Bearer sk-b1",
    ]
    assert resp.api_url == _B_URL
    assert resp.model_name == "zephyr"


def test_zero_key_provider_warns_and_error_names_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a zero-key provider failing with a generic "last
    # failure: unknown" — construction must warn with env-var NAMES,
    # never values.
    scripted = _Scripted()
    with pytest.warns(UserWarning) as caught:
        client = LLMClient(
            _models_ab(),
            transport=httpx.MockTransport(scripted.handler),
            sleep=scripted,
        )
    messages = [str(warning.message) for warning in caught]
    assert any("prov_a" in m and "T15_KEY_A1" in m for m in messages)
    assert any("prov_b" in m and "T15_KEY_B2" in m for m in messages)
    assert not any("sk-" in m for m in messages)  # names, never values
    with pytest.raises(LLMError, match="no API keys resolved") as excinfo:
        client.generate(_MESSAGES, "zephyr")
    message = str(excinfo.value)
    assert "prov_a" in message and "prov_b" in message
    assert "T15_KEY_B2" in message  # unresolved env names, no values
    assert scripted.auths == []  # no request was ever attempted


def test_rate_limited_keys_reopen_on_next_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a 429-exhausted key staying benched forever
    # (per-minute windows reopen on the next generate() call).
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError):
        client.generate(_MESSAGES, "zephyr")  # reset retry 429s too
    resp = client.generate(_MESSAGES, "zephyr")  # window reopened
    assert resp.text == "hi"
    assert scripted.auths == [
        "Bearer sk-a1",
        "Bearer sk-a2",
        "Bearer sk-a1",  # reset retry
        "Bearer sk-a2",  # gen2: pointer resumes, both keys reopened
    ]


def test_auth_exhausted_keys_never_rejoin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the reopen sweeping auth-rejected keys back in
    # (a 401'd key stays out; the error must not say "unknown").
    scripted = _Scripted()
    scripted.add(401, {"error": {"message": "bad key"}})
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": None},  # one key only
    )
    with pytest.raises(LLMError, match="key rejected \\(HTTP 401\\)"):
        client.generate(_MESSAGES, "zephyr")
    with pytest.raises(
        LLMError,
        match=r"all keys of provider\(s\) 'prov_a' are exhausted",
    ):
        client.generate(_MESSAGES, "zephyr")
    assert scripted.auths == ["Bearer sk-a1"]  # no further requests


def test_env_file_loaded_with_real_env_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Discriminates: file values overriding the process environment
    # (real environment must win) or a missing var dropping a key.
    env_file = tmp_path / ".env"
    env_file.write_text(
        'T15_KEY_A1=file-a1\n# comment line\nT15_KEY_B1="file-b1"\n',
        encoding="utf-8",
    )
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    monkeypatch.setenv("T15_KEY_A1", "env-a1")  # beats the file
    monkeypatch.chdir(tmp_path)  # .env discovered in the cwd
    client = LLMClient(
        _models_ab(),
        transport=httpx.MockTransport(scripted.handler),
        sleep=scripted,
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.auths == ["Bearer env-a1", "Bearer file-b1"]
    assert resp.api_url == _B_URL  # prov_a key2 unresolved → skipped


def test_timeout_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    # Discriminates: httpx's 5 s default read timeout creeping back.
    scripted = _Scripted()
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    assert client.timeout.connect == 10.0
    assert client.timeout.read == 110.0


def test_unknown_model_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    scripted = _Scripted()
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    with pytest.raises(LLMError, match="no provider serves"):
        client.generate(_MESSAGES, "gpt-5-turbo")
    assert scripted.auths == []


def test_keyring_round_robin_skips_and_resets() -> None:
    ring = KeyRing(["k1", "k2", "k3"])
    assert ring.next_key() == "k1"
    assert ring.next_key() == "k2"
    ring.mark_exhausted("k2")
    assert ring.next_key() == "k3"
    assert ring.next_key() == "k1"  # wraps, skips the exhausted key
    ring.reset()  # rate windows are per-minute, not permanent
    assert ring.next_key() == "k2"


def test_keyring_exhaustion_returns_none() -> None:
    ring = KeyRing(["k1"])
    ring.mark_exhausted("k1")
    assert ring.next_key() is None
    ring.reset()
    assert ring.next_key() == "k1"
    assert KeyRing([]).next_key() is None


def test_keyring_reset_reopens_only_rate_limited() -> None:
    # Discriminates: reset() sweeping permanently retired keys back
    # in (rate windows reopen; auth rejections never do).
    ring = KeyRing(["k1", "k2"])
    ring.mark_exhausted("k1")  # rate-limited (default)
    ring.mark_exhausted("k2", permanent=True)  # auth-rejected
    assert ring.next_key() is None
    ring.reset()
    assert ring.next_key() == "k1"  # rate-limited reopened
    ring.mark_exhausted("k1")  # bench it again so only k2 remains
    assert ring.next_key() is None  # k2 was permanent — still out


def test_keyring_repr_never_contains_key_material() -> None:
    ring = KeyRing(["super-secret-value"])
    assert "super-secret-value" not in repr(ring)
    assert "super-secret-value" not in str(ring)


def test_sanity_check_usage_flags_divergence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Hidden reasoning: 5000 reported vs ~250 implied (>5x) — a note.
    scripted = _Scripted()
    usage = {"prompt_tokens": 10, "completion_tokens": 5000}
    scripted.add(200, _reply(content="a" * 1000, usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    note = sanity_check_usage(resp.text, resp)
    assert note is not None
    assert "5000" in note


def test_sanity_check_usage_empty_text_with_reported_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the empty-reply boundary — ANY reported output
    # token with zero visible text is the hidden-reasoning signature.
    scripted = _Scripted()
    usage = {"prompt_tokens": 10, "completion_tokens": 3}
    scripted.add(200, _reply(content="", usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    note = sanity_check_usage(resp.text, resp)
    assert note is not None
    assert "infinite" in note


def test_sanity_check_usage_quiet_when_aligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted = _Scripted()
    usage = {"prompt_tokens": 10, "completion_tokens": 25}
    scripted.add(200, _reply(content="a" * 100, usage=usage))
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert sanity_check_usage(resp.text, resp) is None


def test_duplicate_provider_name_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a duplicate provider name silently dropping that
    # provider's keys (last-wins dict write).
    monkeypatch.setenv("T15_KEY_A1", "test-key")
    models = {
        "providers": [
            {
                "name": "prov_a",
                "api_url": "https://a",
                "keys_env": ["T15_KEY_A1"],
            },
            {
                "name": "prov_a",
                "api_url": "https://b",
                "keys_env": ["T15_KEY_A1"],
            },
        ],
        "models": [],
    }
    with pytest.raises(LLMError, match="duplicate provider 'prov_a'"):
        LLMClient(models)


def test_duplicate_canonical_model_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: two entries claiming the same canonical model,
    # only the last alias mapping surviving.
    monkeypatch.setenv("T15_KEY_A1", "test-key")
    models = {
        "providers": [
            {
                "name": "prov_a",
                "api_url": "https://a",
                "keys_env": ["T15_KEY_A1"],
            },
        ],
        "models": [
            {"canonical": "zephyr", "providers": {"prov_a": "a/z1"}},
            {"canonical": "zephyr", "providers": {"prov_a": "a/z2"}},
        ],
    }
    with pytest.raises(LLMError, match="duplicate canonical model 'zephyr'"):
        LLMClient(models)


def test_env_file_accepts_export_prefix(tmp_path: Path) -> None:
    # Discriminates: the shell form "export KEY=VALUE" not resolving.
    env_file = tmp_path / ".env"
    env_file.write_text(
        "export T15_KEY_EXPORTED=sk-exported\n", encoding="utf-8"
    )
    parsed = _parse_env_file(env_file)
    assert parsed == {"T15_KEY_EXPORTED": "sk-exported"}


def test_decoding_error_retried_like_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: DecodingError not being a TransportError subclass
    # (verified in this httpx) — a truncated body must still retry.
    scripted = _Scripted()
    scripted.add_error(httpx.DecodingError("truncated body"))
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "hi"
    assert scripted.auths == ["Bearer sk-a1"] * 2  # same key
    assert scripted.sleeps == [1.0]  # transport-style backoff


def test_transient_400_gate_is_substring_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an exact-match 400 gate disabled by one wording
    # change upstream (a variant message must still retry).
    scripted = _Scripted()
    scripted.add(
        400,
        {"error": {"message": "Provider returned error: upstream timeout"}},
    )
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "hi"
    assert resp.retries == 1
    assert scripted.auths == ["Bearer sk-a1"] * 2  # same key
    assert scripted.sleeps == [1.0]  # backoff, not pacing


def test_provider_error_message_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: an unbounded provider message in the raised
    # LLMError while the text fallback truncates at 200.
    scripted = _Scripted()
    scripted.add(400, {"error": {"message": "x" * 300}})
    client = _client(
        scripted, _models_a(), monkeypatch, {"T15_KEY_A1": "sk-a1"}
    )
    with pytest.raises(LLMError) as excinfo:
        client.generate(_MESSAGES, "zephyr")
    assert str(excinfo.value).count("x") == 200


def test_pre_request_deadline_raise_leaves_next_call_unpaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a deadline-exceeded raise BEFORE any HTTP going
    # out counting as a request (the phantom pace must not happen).
    scripted = _Scripted()
    scripted.add(200, _reply())  # consumed by the second call only
    readings = iter([1000.0, 2000.0])

    def two_phase_clock() -> float:
        return next(readings, 2000.0)

    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        clock=two_phase_clock,
    )
    with pytest.raises(LLMDeadlineExceeded):
        client.generate(_MESSAGES, "zephyr", deadline=1500.0)
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "hi"
    assert scripted.sleeps == []  # no phantom 4 s pace
    assert len(scripted.auths) == 1  # exactly one HTTP call


def test_content_list_of_parts_joins_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: str() over a multimodal content list — a Python
    # repr no extractor can parse (only text parts are joined).
    scripted = _Scripted()
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Step one: "},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://x/y.png"},
                        },
                        {"type": "text", "text": "print(1)"},
                    ],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    scripted.add(200, body)
    client = _client(
        scripted, _models_a(), monkeypatch, {"T15_KEY_A1": "sk-a1"}
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == "Step one: print(1)"


def test_content_list_without_text_parts_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a list with no text parts yielding a list repr
    # as the reply text (must be empty instead).
    scripted = _Scripted()
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "u"}},
                    ],
                },
                "finish_reason": "length",
            }
        ]
    }
    scripted.add(200, body)
    client = _client(
        scripted, _models_a(), monkeypatch, {"T15_KEY_A1": "sk-a1"}
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.text == ""


def test_provider_url_override_never_carries_foreign_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the T19 review regression — an override naming
    # provider A's URL keeping provider B reachable, so a fallback
    # after A's 401s sent B's key and B's alias to A's endpoint. B
    # must be unreachable once A's URL is requested.
    scripted = _Scripted()
    scripted.add(401, {"error": {"message": "bad key"}})
    scripted.add(401, {"error": {"message": "bad key"}})
    scripted.add(200, _reply())  # the buggy B attempt — must stay unused
    seen: list[tuple[str, str | None]] = []
    real_handler = scripted.handler

    def handler_recording(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        return real_handler(request)

    scripted.handler = handler_recording  # type: ignore[method-assign]
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
        provider_url=_A_URL,
    )
    with pytest.raises(LLMError, match="all providers exhausted"):
        client.generate(_MESSAGES, "zephyr")
    assert seen == [
        (f"{_A_URL}/chat/completions", "Bearer sk-a1"),
        (f"{_A_URL}/chat/completions", "Bearer sk-a2"),
    ]
    assert len(scripted.auths) == 2  # B's keys never fired


def test_no_override_fallback_uses_each_providers_own_url_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the binding rule leaking into the normal path —
    # without an override each provider serves from its own api_url
    # with its own key.
    scripted = _Scripted()
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(429, {"error": {"message": "rate limited"}})
    scripted.add(200, _reply())
    seen: list[tuple[str, str | None]] = []
    real_handler = scripted.handler

    def handler_recording(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        return real_handler(request)

    scripted.handler = handler_recording  # type: ignore[method-assign]
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert seen == [
        (f"{_A_URL}/chat/completions", "Bearer sk-a1"),
        (f"{_A_URL}/chat/completions", "Bearer sk-a2"),
        (f"{_B_URL}/chat/completions", "Bearer sk-b1"),
    ]
    assert resp.api_url == _B_URL


def test_override_matching_no_provider_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a custom proxy URL silently inheriting every
    # provider's key ring — refused; it needs the provider named, and
    # the message must use the CLI's flag name, not just the kwarg.
    scripted = _Scripted()
    with pytest.raises(
        LLMError, match="matches no configured provider"
    ) as excinfo:
        _client(
            scripted,
            _models_ab(),
            monkeypatch,
            {
                "T15_KEY_A1": "sk-a1",
                "T15_KEY_A2": "sk-a2",
                "T15_KEY_B1": "sk-b1",
                "T15_KEY_B2": "sk-b2",
            },
            provider_url="https://proxy.example/v1",
        )
    message = str(excinfo.value)
    assert "--provider NAME" in message
    assert "provider=<name>" in message
    assert scripted.auths == []


def test_override_with_named_provider_binds_only_that_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: provider= naming whose credentials and alias the
    # override endpoint must use.
    override = "https://proxy.example/v1"
    scripted = _Scripted()
    scripted.add(200, _reply())
    client = _client(
        scripted,
        _models_ab(),
        monkeypatch,
        {
            "T15_KEY_A1": "sk-a1",
            "T15_KEY_A2": "sk-a2",
            "T15_KEY_B1": "sk-b1",
            "T15_KEY_B2": "sk-b2",
        },
        provider_url=override,
        provider="prov_b",
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert scripted.auths == ["Bearer sk-b1"]  # provider B's key only
    assert scripted.bodies[0]["model"] == "b/zephyr-free"  # B's alias
    assert resp.api_url == override  # the override is what is reported


def test_override_unknown_provider_name_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a typo'd provider= name silently matching
    # nothing (or everything).
    scripted = _Scripted()
    with pytest.raises(LLMError, match="no configured provider named"):
        _client(
            scripted,
            _models_ab(),
            monkeypatch,
            {
                "T15_KEY_A1": "sk-a1",
                "T15_KEY_A2": "sk-a2",
                "T15_KEY_B1": "sk-b1",
                "T15_KEY_B2": "sk-b2",
            },
            provider_url="https://proxy.example/v1",
            provider="nope",
        )
    assert scripted.auths == []


def test_provider_url_trailing_slash_is_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: a trailing slash in the override doubling the
    # path separator (the override matches after rstrip("/"), is kept
    # verbatim, and the request appends exactly one /chat/completions).
    scripted = _Scripted()
    scripted.add(200, _reply())
    seen: list[str] = []
    real_handler = scripted.handler

    def handler_recording(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return real_handler(request)

    scripted.handler = handler_recording  # type: ignore[method-assign]
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
        provider_url=f"{_A_URL}/",
    )
    client.generate(_MESSAGES, "zephyr")
    assert seen == ["https://a.example/v1/chat/completions"]


def test_reasoning_tokens_reported_separately_are_included(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A reasoning count LARGER than completion_tokens cannot be a
    # subset — the provider reported it separately; it counts in.
    usage = {
        "completion_tokens": 50,
        "completion_tokens_details": {"reasoning_tokens": 120},
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.output_tokens == 170
    # usage_raw stays the whole provider dict (the rule adds no key).
    assert resp.usage_raw == {
        "completion_tokens": 50,
        "completion_tokens_details": {"reasoning_tokens": 120},
        "estimated_fields": ["prompt_tokens"],
    }


def test_reasoning_tokens_inside_completion_are_not_double_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: adding the reasoning detail on top although it is
    # a subset of the reported completion count.
    usage = {
        "completion_tokens": 200,
        "completion_tokens_details": {"reasoning_tokens": 120},
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.output_tokens == 200


def test_boolean_reasoning_tokens_are_not_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: JSON `true` deserializes to True — an int to
    # isinstance — and True > 0 would add 1 to a zero completion
    # count. A boolean is not a token count: output_tokens stays 0.
    usage = {
        "completion_tokens": 0,
        "completion_tokens_details": {"reasoning_tokens": True},
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.output_tokens == 0
    # usage_raw stays the whole provider dict, verbatim.
    assert resp.usage_raw["completion_tokens_details"] == {
        "reasoning_tokens": True
    }


def test_usage_without_details_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Discriminates: the no-details payload drifting into the new rule
    # (plain counts stay verbatim, nothing added).
    usage = {"prompt_tokens": 100, "completion_tokens": 50}
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 100
    assert resp.output_tokens == 50
    assert resp.usage_raw == usage


def test_openrouter_reasoning_subset_is_counted_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # OpenRouter's documented usage: reasoning_tokens is a breakdown
    # of completion_tokens — subtracting it gives visible output, so
    # the completion count already contains the reasoning tokens.
    # https://openrouter.ai/docs/best-practices/reasoning-tokens
    usage = {
        "prompt_tokens": 12,
        "completion_tokens": 302,
        "completion_tokens_details": {"reasoning_tokens": 301},
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 12
    assert resp.output_tokens == 302


def test_groq_usage_without_reasoning_field_is_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Groq's documented usage object carries no reasoning field —
    # reasoning leaves via the message, not the usage counts.
    # https://console.groq.com/docs/api-reference#chat-create
    usage = {
        "prompt_tokens": 18,
        "completion_tokens": 556,
        "total_tokens": 574,
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 18
    assert resp.output_tokens == 556
    assert "completion_tokens_details" not in resp.usage_raw


def test_google_usage_without_reasoning_field_is_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Google's OpenAI-compatibility docs are silent on reasoning in
    # the usage object — thoughts are counted only in the native API.
    # https://ai.google.dev/gemini-api/docs/openai
    usage = {"prompt_tokens": 100, "completion_tokens": 50}
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 100
    assert resp.output_tokens == 50
    assert "completion_tokens_details" not in resp.usage_raw


def test_nvidia_reasoning_subset_is_counted_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NVIDIA's documented usage: completion_tokens stays the combined
    # total of reasoning and content tokens (5 = 2 reasoning + 3 text).
    # https://docs.nvidia.com/nim/large-language-models/
    # 2.0.10/get-started/advanced/get-started-nemotron-3.5-lightning
    usage = {
        "prompt_tokens": 41,
        "completion_tokens": 5,
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    scripted = _Scripted()
    scripted.add(200, _reply(usage=usage))
    client = _client(
        scripted,
        _models_a(),
        monkeypatch,
        {"T15_KEY_A1": "sk-a1", "T15_KEY_A2": "sk-a2"},
    )
    resp = client.generate(_MESSAGES, "zephyr")
    assert resp.input_tokens == 41
    assert resp.output_tokens == 5
