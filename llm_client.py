"""Shared OpenAI-compatible client used by all agents.

All LLM calls go through the LiteLLM proxy at _ENDPOINT.
The API key is read from environment_variables.json (LITELLM_API_KEY first,
then OPENAI_API_KEY) and prefixed with "Bearer " per the proxy convention.
"""

import os
import json
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_VARS_PATH = os.path.join(_DIR, "..", "..", "environment_variables.json")

_ENDPOINT = ""  # set OPENAI_ENDPOINT in .env (LiteLLM / OpenAI-compatible base URL)
_DEFAULT_MODEL = "gpt-5.2"
_VISION_MODEL = "gpt-4o"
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
    """Load the proxy API key from .env, JSON config, or environment variables."""
    # try .env next to llm_client.py first
    _load_dotenv(os.path.join(_DIR, ".env"))
    if os.path.isfile(_ENV_VARS_PATH):
        with open(_ENV_VARS_PATH) as f:
            cfg = json.load(f)
        for k in ("LITELLM_API_KEY", "OPENAI_API_KEY"):
            val = cfg.get(k)
            if val:
                return val.strip()
    key = os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    raise EnvironmentError(
        f"No API key found. Set LITELLM_API_KEY or OPENAI_API_KEY in env or {_ENV_VARS_PATH}")


def get_endpoint() -> str:
    """Return the LiteLLM proxy base URL (OPENAI_ENDPOINT from .env if set)."""
    _load_dotenv(os.path.join(_DIR, ".env"))
    endpoint = os.environ.get("OPENAI_ENDPOINT") or _ENDPOINT
    if not endpoint:
        raise EnvironmentError(
            "No endpoint found. Set OPENAI_ENDPOINT (LiteLLM / OpenAI-compatible base URL) in .env")
    return endpoint


def get_vlm_model() -> str:
    """Return the configured vision/spatial-reasoning model (OPENAI_VLM_MODEL
    from .env if set). Shared by chat_with_images and any text-only caller
    that wants the same model choice without going through an image call."""
    _load_dotenv(os.path.join(_DIR, ".env"))
    return os.environ.get("OPENAI_VLM_MODEL") or _VISION_MODEL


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
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        model = model or self.model
        kwargs: Dict[str, Any] = dict(
            model=model,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        if response_format:
            kwargs["response_format"] = response_format

        tag = f"[llm:{model}]"
        print(f"{tag} Calling LLM proxy (timeout={_TIMEOUT}s) …")
        t0 = time.time()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            # Some models (e.g. newer gpt-5.x reasoning variants) reject any
            # temperature other than their locked default and error instead of
            # silently ignoring it — retry once without overriding it at all.
            if "temperature" in str(e).lower() and "does not support" in str(e).lower():
                kwargs.pop("temperature", None)
                resp = self._client.chat.completions.create(**kwargs)
            else:
                raise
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
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
        return _strip_em_dashes(json.loads(raw))


def _strip_em_dashes(obj: Any) -> Any:
    """Recursively rewrite em/en dashes out of every string in a parsed JSON
    response. Enforced here (rather than trusting the prompt) so NO fill call in
    any template can slip an em dash into card copy -- models reach for them even
    when told not to. An em dash joining two clauses becomes a comma; an en dash
    (usually a numeric range like "2021-2025") becomes a plain hyphen. Also
    collapses the double spaces that leaves behind."""
    if isinstance(obj, str):
        s = obj.replace(" — ", ", ").replace("—", ", ")
        s = s.replace(" – ", ", ").replace("–", "-")
        while "  " in s:
            s = s.replace("  ", " ")
        return s.strip()
    if isinstance(obj, list):
        return [_strip_em_dashes(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _strip_em_dashes(v) for k, v in obj.items()}
    return obj

    def chat_with_images(
        self,
        text_prompt: str,
        image_b64_list: List[str],
        system_prompt: str = "You are a helpful assistant.",
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        model = model or get_vlm_model()
        content: List[Dict[str, Any]] = [{"type": "text", "text": text_prompt}]
        for b64 in image_b64_list:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        kwargs: Dict[str, Any] = dict(
            model=model,
            temperature=0.2,
            max_tokens=max_tokens or self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )
        if response_format:
            kwargs["response_format"] = response_format

        tag = f"[llm:{model}-vision]"
        print(f"{tag} Calling LLM proxy …")
        t0 = time.time()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            # Some models (e.g. newer gpt-5.x reasoning variants) reject any
            # temperature other than their locked default and error instead of
            # silently ignoring it — retry once without overriding it at all.
            if "temperature" in str(e).lower() and "does not support" in str(e).lower():
                kwargs.pop("temperature", None)
                resp = self._client.chat.completions.create(**kwargs)
            else:
                raise
        print(f"{tag} Done in {time.time() - t0:.1f}s")
        return resp.choices[0].message.content
