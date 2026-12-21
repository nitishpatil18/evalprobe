"""call_json behaviour with a mocked litellm. No network calls."""
import importlib
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from evalprobe import LLMError

llm = importlib.import_module("evalprobe.llm")


class Reply(BaseModel):
    answer: str
    n: int = 0


def fake_completion(content=None, exc=None, seen=None):
    def completion(**kwargs):
        if seen is not None:
            seen.update(kwargs)
        if exc is not None:
            raise exc
        msg = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
    return completion


def run(monkeypatch, content=None, exc=None, seen=None):
    monkeypatch.setattr(llm.litellm, "completion", fake_completion(content, exc, seen))
    return llm.call_json("prompt", Reply, model="m")


def test_plain_json(monkeypatch):
    assert run(monkeypatch, '{"answer": "x", "n": 2}') == Reply(answer="x", n=2)


def test_json_in_code_fence(monkeypatch):
    out = run(monkeypatch, '```json\n{"answer": "x"}\n```')
    assert out.answer == "x"


def test_json_with_surrounding_prose(monkeypatch):
    out = run(monkeypatch, 'Sure! Here is the result: {"answer": "x"} Hope that helps.')
    assert out.answer == "x"


def test_unparseable_raises_llmerror(monkeypatch):
    with pytest.raises(LLMError, match="Could not parse JSON"):
        run(monkeypatch, "I cannot answer that")


def test_schema_mismatch_raises_llmerror(monkeypatch):
    with pytest.raises(LLMError, match="didn't match schema"):
        run(monkeypatch, '{"wrong": 1}')


def test_empty_content_raises_llmerror(monkeypatch):
    with pytest.raises(LLMError, match="empty content"):
        run(monkeypatch, "")


def test_api_error_is_wrapped(monkeypatch):
    with pytest.raises(LLMError, match="LLM call failed for model 'm'"):
        run(monkeypatch, exc=RuntimeError("rate limited"))


def test_call_requests_retries_and_drops_unsupported_params(monkeypatch):
    seen = {}
    run(monkeypatch, '{"answer": "x"}', seen=seen)
    assert seen["num_retries"] == llm.DEFAULT_RETRIES >= 1
    assert seen["drop_params"] is True
    assert seen["temperature"] == 0.0


def rate_limit_error(msg="Please try again in 6s."):
    return llm.litellm.RateLimitError(message=msg, llm_provider="groq", model="m")


def test_retry_after_parsing():
    assert llm._retry_after(rate_limit_error("try again in 6s")) == 6.5
    assert llm._retry_after(rate_limit_error("try again in 20.5s")) == 21.0
    assert llm._retry_after(rate_limit_error("try again in 14m24s")) == 864.5
    assert llm._retry_after(rate_limit_error("no hint")) == 5.0


def test_rate_limit_is_waited_out(monkeypatch):
    sleeps, calls = [], {"n": 0}
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)

    def completion(**kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise rate_limit_error()
        msg = SimpleNamespace(content='{"answer": "ok"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr(llm.litellm, "completion", completion)
    assert llm.call_json("p", Reply, model="m").answer == "ok"
    assert calls["n"] == 3 and sleeps == [6.5, 6.5]


def test_rate_limit_gives_up(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm.litellm, "completion", fake_completion(exc=rate_limit_error()))
    with pytest.raises(LLMError, match="LLM call failed"):
        llm.call_json("p", Reply, model="m")


def test_daily_limit_fails_fast(monkeypatch):
    sleeps, calls = [], {"n": 0}
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)

    def completion(**kwargs):
        calls["n"] += 1
        raise rate_limit_error("requests per day. Please try again in 14m24s.")

    monkeypatch.setattr(llm.litellm, "completion", completion)
    with pytest.raises(LLMError, match="per day"):
        llm.call_json("p", Reply, model="m")
    assert calls["n"] == 1 and sleeps == []


def test_min_interval_spaces_calls(monkeypatch):
    sleeps = []
    clock = {"t": 100.0}
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm.time, "sleep", lambda s: (sleeps.append(round(s, 3)), clock.__setitem__("t", clock["t"] + s)))
    monkeypatch.setattr(llm, "_last_call", 0.0)
    llm.set_min_interval(6.0)
    try:
        llm._throttle()          # first call: last_call far in the past, no wait
        clock["t"] += 2.0
        llm._throttle()          # 2s later: must wait 4s
    finally:
        llm.set_min_interval(0)
    assert sleeps == [4.0]
