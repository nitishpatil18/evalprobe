"""LLM call wrapper with reliable JSON parsing."""
import json
import re
import threading
import time
from typing import Type, TypeVar
import litellm
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_RETRIES = 3
RATE_LIMIT_ATTEMPTS = 8
MAX_RATE_LIMIT_WAIT = 60.0


class LLMError(Exception):
    """Raised when LLM call or parsing fails."""
    pass


def _extract_json(content: str):
    """Parse a JSON object out of an LLM reply.

    Handles the usual ways models wrap JSON: markdown code fences and a
    sentence of prose before or after the object. Raises json.JSONDecodeError
    if no JSON object can be found.
    """
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]  # drop the opening fence, e.g. ```json
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def _retry_after(err: Exception) -> float:
    """Seconds the provider asks us to wait, from "try again in 6s" or
    "try again in 14m24s" in the error message. 5s when there is no hint."""
    m = re.search(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s", str(err))
    if not m:
        return 5.0
    return int(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5


_throttle_lock = threading.Lock()
_min_interval = 0.0
_last_call = 0.0


def set_min_interval(seconds: float) -> None:
    """Space LLM calls at least this many seconds apart (across threads).

    Use it to stay under a provider's requests-per-minute limit instead of
    hitting it and waiting. 0 turns it off.
    """
    global _min_interval
    _min_interval = max(0.0, float(seconds))


def _throttle() -> None:
    global _last_call
    if _min_interval <= 0:
        return
    with _throttle_lock:
        wait = _last_call + _min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _completion_with_rate_limit_wait(**kwargs):
    """litellm.completion, waiting out short rate limits (per minute).

    A limit that needs more than MAX_RATE_LIMIT_WAIT seconds to clear (a
    daily quota, say) is raised at once. Retrying it would only burn
    requests.
    """
    for attempt in range(RATE_LIMIT_ATTEMPTS):
        _throttle()
        try:
            return litellm.completion(**kwargs)
        except litellm.RateLimitError as e:
            wait = _retry_after(e)
            if attempt == RATE_LIMIT_ATTEMPTS - 1 or wait > MAX_RATE_LIMIT_WAIT:
                raise
            time.sleep(wait)


def call_json(
    prompt: str,
    schema: Type[T],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
) -> T:
    """Call LLM and parse response as a pydantic model.

    Asks for JSON mode and silently drops it for providers that do not
    support it (the prompts also demand JSON, and parsing tolerates code
    fences and surrounding prose). Transient API errors such as rate limits
    are retried and rate limits are waited out. Raises LLMError with a clear message on failure.
    """
    try:
        response = _completion_with_rate_limit_wait(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            response_format={"type": "json_object"},
            drop_params=True,
            num_retries=DEFAULT_RETRIES,
        )
    except Exception as e:
        raise LLMError(f"LLM call failed for model '{model}': {e}") from e

    content = response.choices[0].message.content
    if not content:
        raise LLMError(f"LLM returned empty content. Model: {model}")

    try:
        data = _extract_json(content)
    except json.JSONDecodeError as e:
        raise LLMError(
            f"Could not parse JSON from LLM. First 500 chars: {content[:500]}"
        ) from e

    try:
        return schema.model_validate(data)
    except Exception as e:
        raise LLMError(
            f"LLM output didn't match schema {schema.__name__}. Got: {data}"
        ) from e
