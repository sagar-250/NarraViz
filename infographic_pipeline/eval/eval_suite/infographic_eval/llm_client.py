"""Shared OpenAI-compatible client for LLM calls, text and vision.

All calls go through the LiteLLM proxy at _ENDPOINT. The API key is read
from ../.env (LITELLM_API_KEY first, then OPENAI_API_KEY) and prefixed with
"Bearer " per the proxy convention. Used both for pure-text semantic
reasoning (e.g. flow.py's reading-order inference) and for vision/grounding
calls (detect_boxes.py's card element detection, via gemini-2.5-pro routed
through this same proxy).
"""

import base64
import os
import json
import time
from typing import Any, Dict, Optional

from openai import OpenAI

_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_PATH = os.path.join(_DIR, "..", ".env")

_ENDPOINT = ""  # set OPENAI_ENDPOINT in ../.env (LiteLLM / OpenAI-compatible base URL)
_DEFAULT_MODEL = "gpt-5.2"
_TIMEOUT = 180


def _load_dotenv(path: str) -> None:
    """Parse a .env file and inject missing keys into os.environ."""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def load_api_key() -> str:
    """Load the proxy API key from .env or environment variables."""
    _load_dotenv(_ENV_PATH)
    key = os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    raise EnvironmentError(f"No API key found. Set LITELLM_API_KEY or OPENAI_API_KEY in {_ENV_PATH}")


def get_endpoint() -> str:
    """Return the proxy base URL from OPENAI_ENDPOINT (.env or environment)."""
    _load_dotenv(_ENV_PATH)
    endpoint = os.environ.get("OPENAI_ENDPOINT") or _ENDPOINT
    if not endpoint:
        raise EnvironmentError(f"No endpoint found. Set OPENAI_ENDPOINT in {_ENV_PATH} or the environment")
    return endpoint


class LLMClient:
    """Thin wrapper around OpenAI client for synchronous chat completions."""

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = "Bearer " + load_api_key()
        self._client = OpenAI(
            base_url=get_endpoint(),
            api_key=api_key,
            timeout=_TIMEOUT,
        )

    def chat(
        self,
        user_prompt: str,
        system_prompt: str = "You are a helpful assistant.",
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        kwargs: Dict[str, Any] = dict(
            model=self.model,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        if response_format:
            kwargs["response_format"] = response_format

        tag = f"[llm:{self.model}]"
        print(f"{tag} Calling LLM proxy (timeout={_TIMEOUT}s) …")
        t0 = time.time()
        resp = self._client.chat.completions.create(**kwargs)
        print(f"{tag} Done in {time.time() - t0:.1f}s")
        return resp.choices[0].message.content

    def chat_json(
        self,
        user_prompt: str,
        system_prompt: str = "You are a helpful assistant.",
        **kwargs,
    ) -> Dict[str, Any]:
        raw = self.chat(
            user_prompt,
            system_prompt,
            response_format={"type": "json_object"},
            **kwargs,
        )
        return _parse_json_maybe_fenced(raw)

    def chat_json_with_image(
        self,
        user_prompt: str,
        image_path: str,
        *,
        mime_type: str = "image/png",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        kwargs: Dict[str, Any] = dict(
            model=self.model,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    ],
                }
            ],
        )

        tag = f"[llm:{self.model}]"
        print(f"{tag} Calling LLM proxy with image (timeout={_TIMEOUT}s) …")
        t0 = time.time()
        resp = self._client.chat.completions.create(**kwargs)
        print(f"{tag} Done in {time.time() - t0:.1f}s")
        return _parse_json_maybe_fenced(resp.choices[0].message.content)


def _parse_json_maybe_fenced(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
    return json.loads(raw)
