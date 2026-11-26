"""BizGenSlideEvaluator — implements the BizGen-paper holistic slide-deck judge prompt.

Runs the exact grading rubric from the BizGen paper (Aesthetics / Prompt
Following / Style Consistency, each 1-10 with a reason) as a single LLM call
over every card image in the deck at once, using each card's caption as its
"prompt".
"""

from __future__ import annotations

import logging
from importlib.resources import files as _res_files
from typing import Any

from pydantic import validate_call

from card_deck_eval._utils import (
    chat,
    clamp_score,
    encode_image,
    format_card_pairs,
    multi_image_message,
    parse_json_response,
)
from card_deck_eval.data_models import CardDeck

_PROMPTS = _res_files('card_deck_eval.prompts')

_logger = logging.getLogger(__name__)

_TEMP = 0.0
_SCORE_LO, _SCORE_HI, _SCORE_DEFAULT = 1, 10, 5

_BIZGEN_SYSTEM = (_PROMPTS / 'bizgen_system.txt').read_text(encoding='utf-8')
_BIZGEN_HUMAN = (_PROMPTS / 'bizgen_human.txt').read_text(encoding='utf-8')

_AXES = ('Aesthetics', 'Prompt Following', 'Style Consistency')


def _card_prompt_text(card) -> str:  # noqa: ANN001 - PlannedCard, kept loose to avoid import cycle in typing
    caption = (card.caption or '').strip()
    if caption:
        return caption
    # fall back to reconstructing a prompt-like description from the spec
    parts = [f'Card type: {card.card_type}']
    if card.requested_layout:
        parts.append(f'Layout: {card.requested_layout}')
    if card.requested_icons:
        parts.append(f'Icons: {", ".join(card.requested_icons)}')
    if card.requested_text:
        parts.append(f'Text: {card.requested_text}')
    return ' | '.join(parts)


class BizGenSlideEvaluator:
    """Score a full card deck using the BizGen paper's holistic judge rubric.

    A single vision-LLM call is made with every card's rendered image (in deck
    order) plus its caption used as the per-card "prompt", using the paper's
    system prompt verbatim. Output axes:

    - **Aesthetics** (1-10) — visual polish, palette, composition, absence of
      artifacts/garbled text.
    - **Prompt Following** (1-10) — per-card alignment between the rendered
      image and its prompt/caption.
    - **Style Consistency** (1-10) — cross-card palette/style/font consistency.

    Each axis has a ``score`` and a ``reason``. ``run()`` returns the parsed
    rubric dict under ``bizgen_scores``.

    Parameters
    ----------
    deck : CardDeck
        The rendered cards to evaluate. Each card's ``caption`` is used as its
        "prompt" for the Prompt Following axis; if a card has no caption, a
        prompt-like string is reconstructed from its layout/icons/text spec.
    client : Any
        An ``openai.OpenAI``-compatible client instance (caller-provided).
    model : str
        Vision-capable model identifier (default ``'gpt-4.1'``).
    experiment_name : str, optional
        Optional experiment/run label, threaded through for tracking.
    """

    @validate_call
    def __init__(
        self,
        deck: CardDeck,
        client: Any,
        model: str = 'gpt-4.1',
        experiment_name: str | None = None,
    ) -> None:
        self.deck = deck
        self.client = client
        self.model = model
        self.experiment_name = experiment_name

    def run(self) -> dict[str, Any]:
        images: list[tuple[str, str]] = []
        card_pairs: list[tuple[str, str]] = []
        for card in self.deck.cards:
            try:
                images.append(encode_image(card.image_path))
            except OSError as e:
                _logger.warning('BizGenSlideEvaluator: could not read image for card=%s: %s', card.card_id, e)
                return {'_error': f'Image read failed for card {card.card_id}: {e}'}
            card_pairs.append((card.card_type, _card_prompt_text(card)))

        prompt_list = format_card_pairs(card_pairs)
        human = _BIZGEN_HUMAN.format(PROMPT_LIST=prompt_list)
        content = multi_image_message(images, human, captions=None)

        try:
            raw = chat(self.client, self.model, _BIZGEN_SYSTEM, content, temperature=_TEMP, max_tokens=1024)
        except Exception as e:  # noqa: BLE001
            _logger.warning('BizGenSlideEvaluator: LLM call failed: %s', e)
            return {'_error': f'LLM call failed: {e}'}

        parsed = parse_json_response(raw)
        if parsed.get('_parse_error'):
            return {'_error': f"Unparseable model output: {parsed.get('_raw', '')[:2000]}"}

        result: dict[str, Any] = {}
        for axis in _AXES:
            axis_data = parsed.get(axis, {}) if isinstance(parsed.get(axis), dict) else {}
            result[axis] = {
                'score': clamp_score(axis_data.get('score'), _SCORE_LO, _SCORE_HI, _SCORE_DEFAULT),
                'reason': str(axis_data.get('reason', '')).strip(),
            }

        return {'bizgen_scores': result, 'experiment_name': self.experiment_name}
