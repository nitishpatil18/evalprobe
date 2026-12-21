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
