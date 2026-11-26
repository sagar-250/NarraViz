"""Thin LLM-call layer: retrying chat, robust JSON parsing, bounded concurrency.

Mirrors the conventions already used in ``clustering/evaluator.py`` (Bearer
api-key, tenacity retries, ThreadPoolExecutor fan-out, fence-stripping JSON
parser) so behaviour against the proxy is consistent.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from openai import (APIConnectionError, APITimeoutError, InternalServerError,
                    OpenAI, RateLimitError)
from tenacity import (retry, retry_if_exception_type, stop_after_attempt,
                      wait_random_exponential)


@retry(
    retry=retry_if_exception_type(
        (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
    ),
    wait=wait_random_exponential(multiplier=2, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
def chat(client: OpenAI, model: str, system: str, user: str,
         session_id: str, *, temperature: float = 0.0) -> str:
    """Single chat completion. Raises on hard failure after retries."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=temperature,
        extra_body={
            "tags": [
                {"key": "session_id", "value": session_id},
                {"key": "pipeline",   "value": "gt-extraction"},
            ]
        },
    )
    return resp.choices[0].message.content or ""


def parse_json(raw: str) -> dict:
    """Parse a model reply that should be JSON, tolerating ``` fences / prose."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # last resort: grab the outermost {...}
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(s[start : end + 1])
        raise


def parallel(fn, items: list, max_workers: int) -> list:
    """Map ``fn`` over ``items`` concurrently, preserving order. Serial fallback."""
    if max_workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        return list(ex.map(fn, items))
