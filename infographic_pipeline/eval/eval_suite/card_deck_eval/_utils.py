"""Shared helpers for the card-deck evaluators: image encoding, JSON-safe
parsing, and vision-chat wrappers around an OpenAI-compatible client.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from card_deck_eval.constants import CATEGORY, HALLUCINATED_ASPECTS, MISSING_ASPECTS, REASONING, SCORE
from card_deck_eval.rubrics import category_for_score, normalize_category

_TIMEOUT = 240
_SCORE_LO, _SCORE_HI, _SCORE_DEFAULT = 1, 5, 3

_EXT_MIME = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
}


def encode_image(path: str) -> tuple[str, str]:
    """Read an image file from disk and return ``(base64_data, mime_type)``."""
    p = Path(path)
    data = p.read_bytes()
    mime = _EXT_MIME.get(p.suffix.lower()) or mimetypes.guess_type(str(p))[0] or 'image/png'
    return base64.b64encode(data).decode('utf-8'), mime


def _json_format_kwargs(model: str) -> dict[str, Any]:
    """Best-effort JSON-mode kwargs for OpenAI-compatible chat completions.

    Some vision models/back-ends reject ``response_format`` outright, so callers
    should treat this as advisory and still robustly parse whatever text comes
    back (see ``parse_json_response``).
    """
    m = (model or '').lower()
    if m.startswith('gpt-4') or m.startswith('gpt-3.5') or m.startswith('o1') or m.startswith('o3'):
        return {'response_format': {'type': 'json_object'}}
    return {}


def parse_json_response(raw: str) -> dict[str, Any]:
    """Robustly parse a (possibly fenced / prefixed) JSON object from model output."""
    raw = (raw or '').strip()
    if raw.startswith('```'):
        raw = raw.split('\n', 1)[1] if '\n' in raw else raw[3:]
        raw = raw.strip()
        if raw.endswith('```'):
            raw = raw[:-3]
        raw = raw.strip()
    try:
        return dict(json.loads(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    m = re.search(r'\{[\s\S]*\}', raw)
    if m:
        try:
            return dict(json.loads(m.group()))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    start = raw.find('{')
    if start != -1:
        fragment = raw[start:]
        last = fragment.rfind('}')
        while last > 0:
            try:
                return dict(json.loads(fragment[: last + 1]))
            except (json.JSONDecodeError, TypeError, ValueError):
                last = fragment.rfind('}', 0, last)
    return {'_raw': raw[:2000], '_parse_error': True}


def image_content_block(image_b64: str, mime_type: str) -> dict[str, Any]:
    """A single OpenAI-style ``image_url`` content block."""
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime_type};base64,{image_b64}'}}


def single_image_message(image_b64: str, mime_type: str, preface: str) -> list[dict[str, Any]]:
    """Text preface + one image, as multimodal ``user`` message content."""
    return [{'type': 'text', 'text': preface}, image_content_block(image_b64, mime_type)]


def multi_image_message(images: list[tuple[str, str]], preface: str, captions: list[str] | None = None) -> list[dict[str, Any]]:
    """Text preface + N images (optionally each preceded by a short caption label).

    Parameters
    ----------
    images : list[tuple[str, str]]
        ``(base64_data, mime_type)`` pairs, in display order.
    preface : str
        Leading instruction text.
    captions : list[str] | None
        If given, must be the same length as ``images``; a ``"Card i: <caption>"``
        text block is inserted immediately before each corresponding image so the
        model can align images to their planner-provided context.
    """
    content: list[dict[str, Any]] = [{'type': 'text', 'text': preface}]
    for i, (b64, mime) in enumerate(images):
        label = f'--- Card {i + 1} ---'
        if captions is not None:
            label += f'\n{captions[i]}'
        content.append({'type': 'text', 'text': label})
        content.append(image_content_block(b64, mime))
    return content


def chat(client: Any, model: str, system: str, user_content: Any, temperature: float, max_tokens: int = 2048) -> str:
    """Single chat-completions call, returning the raw text content (may be empty)."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user_content},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=_TIMEOUT,
        **_json_format_kwargs(model),
    )
    return response.choices[0].message.content or ''


def clamp_score(raw: Any, lo: int, hi: int, default: int) -> int:
    """Coerce a possibly-string/float score into an int within ``[lo, hi]``."""
    try:
        f = float(str(raw))
        i = int(f + 0.5) if f >= 0 else int(f - 0.5)
        return max(lo, min(hi, i))
    except (TypeError, ValueError):
        return default


def format_card_pairs(card_pairs: list[tuple[str, str]]) -> str:
    """Join ``(card_type, content)`` pairs into a text block."""
    return '\n'.join([f'Card Type: {card_type}\nContent: {content}\n' for card_type, content in card_pairs])


def shape_metric_result(parsed: dict[str, Any], raw_fallback: str, include_aspects: bool = False) -> dict[str, Any]:
    """Reshape a parsed LLM response into the standard metric result dict.

    Pulls known fields out with safe defaults (``category`` defaults to
    ``'Undecided'``) rather than trusting the model to always include every
    key. If ``category`` is missing/unrecognized but a score is present, the
    category is derived from the score so the two fields never silently
    disagree.
    """
    if parsed.get('_parse_error'):
        result: dict[str, Any] = {
            SCORE: _SCORE_DEFAULT,
            CATEGORY: category_for_score(_SCORE_DEFAULT),
            REASONING: f'Unparseable model output: {parsed.get("_raw", raw_fallback)[:300]}',
        }
        if include_aspects:
            result[MISSING_ASPECTS] = []
            result[HALLUCINATED_ASPECTS] = []
        return result

    score = clamp_score(parsed.get(SCORE), _SCORE_LO, _SCORE_HI, _SCORE_DEFAULT)
    category = normalize_category(parsed.get(CATEGORY))
    if category == 'Undecided':
        # model omitted/garbled the category — derive it from the score instead
        # of leaving the two fields inconsistent with each other.
        category = category_for_score(score)
    reasoning = parsed.get(REASONING, '')
    result = {
        SCORE: score,
        CATEGORY: category,
        REASONING: str(reasoning).strip() if not isinstance(reasoning, str) else reasoning.strip(),
    }
    if include_aspects:
        missing = parsed.get(MISSING_ASPECTS, [])
        hallucinated = parsed.get(HALLUCINATED_ASPECTS, [])
        result[MISSING_ASPECTS] = missing if isinstance(missing, list) else [str(missing)]
        result[HALLUCINATED_ASPECTS] = hallucinated if isinstance(hallucinated, list) else [str(hallucinated)]
    return result
