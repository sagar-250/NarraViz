"""PromptAdherenceEvaluator — per-card layout / icons&text / content-fidelity scoring."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.resources import files as _res_files
from typing import Any

from pydantic import PositiveInt, validate_call

from card_deck_eval._utils import (
    chat,
    encode_image,
    parse_json_response,
    shape_metric_result,
    single_image_message,
)
from card_deck_eval.constants import (
    CAPTION,
    CARD_TYPE,
    REQUESTED_ICONS,
    REQUESTED_LAYOUT,
    REQUESTED_TEXT,
    RUBRIC_BLOCK,
    SCORE,
    USER_GOAL,
)
from card_deck_eval.data_models import CardDeck, PlannedCard
from card_deck_eval.rubrics import format_rubric_block

_PROMPTS = _res_files('card_deck_eval.prompts')

_logger = logging.getLogger(__name__)

_TEMP = 0.0

_LAYOUT_SYSTEM = (_PROMPTS / 'layout_system.txt').read_text(encoding='utf-8')
_LAYOUT_HUMAN = (_PROMPTS / 'layout_human.txt').read_text(encoding='utf-8')
_ICONS_TEXT_SYSTEM = (_PROMPTS / 'icons_text_system.txt').read_text(encoding='utf-8')
_ICONS_TEXT_HUMAN = (_PROMPTS / 'icons_text_human.txt').read_text(encoding='utf-8')
_CONTENT_FIDELITY_SYSTEM = (_PROMPTS / 'content_fidelity_system.txt').read_text(encoding='utf-8')
_CONTENT_FIDELITY_HUMAN = (_PROMPTS / 'content_fidelity_human.txt').read_text(encoding='utf-8')

_METRICS = ('layout', 'icons_text', 'content_fidelity')


def _fmt_icons(icons: list[str]) -> str:
    return ', '.join(icons) if icons else '(none specified)'


def _fmt_caption(caption: str | None) -> str:
    return caption.strip() if caption and caption.strip() else '(none provided)'


def _score_layout(client: Any, model: str, deck: CardDeck, card: PlannedCard, image_b64: str, mime: str) -> dict[str, Any]:
    human = _LAYOUT_HUMAN.format(
        **{
            USER_GOAL: deck.user_goal,
            CARD_TYPE: card.card_type,
            CAPTION: _fmt_caption(card.caption),
            REQUESTED_LAYOUT: card.requested_layout,
            RUBRIC_BLOCK: format_rubric_block('layout'),
        }
    )
    raw = chat(client, model, _LAYOUT_SYSTEM, single_image_message(image_b64, mime, human), temperature=_TEMP, max_tokens=512)
    return shape_metric_result(parse_json_response(raw), raw_fallback=raw)


def _score_icons_text(client: Any, model: str, deck: CardDeck, card: PlannedCard, image_b64: str, mime: str) -> dict[str, Any]:
    human = _ICONS_TEXT_HUMAN.format(
        **{
            USER_GOAL: deck.user_goal,
            CARD_TYPE: card.card_type,
            CAPTION: _fmt_caption(card.caption),
            REQUESTED_ICONS: _fmt_icons(card.requested_icons),
            REQUESTED_TEXT: card.requested_text or '(none specified)',
            RUBRIC_BLOCK: format_rubric_block('icons_text'),
        }
    )
    raw = chat(
        client, model, _ICONS_TEXT_SYSTEM, single_image_message(image_b64, mime, human), temperature=_TEMP, max_tokens=512
    )
    return shape_metric_result(parse_json_response(raw), raw_fallback=raw)


def _score_content_fidelity(
    client: Any, model: str, deck: CardDeck, card: PlannedCard, image_b64: str, mime: str
) -> dict[str, Any]:
    human = _CONTENT_FIDELITY_HUMAN.format(
        **{
            USER_GOAL: deck.user_goal,
            CARD_TYPE: card.card_type,
            CAPTION: _fmt_caption(card.caption),
            REQUESTED_LAYOUT: card.requested_layout,
            REQUESTED_ICONS: _fmt_icons(card.requested_icons),
            REQUESTED_TEXT: card.requested_text or '(none specified)',
            RUBRIC_BLOCK: format_rubric_block('content_fidelity'),
        }
    )
    raw = chat(
        client,
        model,
        _CONTENT_FIDELITY_SYSTEM,
        single_image_message(image_b64, mime, human),
        temperature=_TEMP,
        max_tokens=768,
    )
    return shape_metric_result(parse_json_response(raw), raw_fallback=raw, include_aspects=True)


_METRIC_FNS = {
    'layout': _score_layout,
    'icons_text': _score_icons_text,
    'content_fidelity': _score_content_fidelity,
}


def _evaluate_card(client: Any, model: str, deck: CardDeck, card: PlannedCard) -> dict[str, Any]:
    try:
        image_b64, mime = encode_image(card.image_path)
    except OSError as e:
        return {'card_id': card.card_id, '_error': f'Image read failed: {e}'}

    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(_METRICS)) as ex:
        futures = {ex.submit(_METRIC_FNS[m], client, model, deck, card, image_b64, mime): m for m in _METRICS}
        for fut in as_completed(futures):
            metric = futures[fut]
            try:
                results[metric] = fut.result()
            except Exception as e:  # noqa: BLE001 - surfaced per-metric, not fatal to the deck
                _logger.warning('PromptAdherenceEvaluator: metric=%s failed for card=%s: %s', metric, card.card_id, e)
                results[metric] = {SCORE: 3, 'reasoning': f'Failed: {e}'}
    return {'card_id': card.card_id, **{m: results[m] for m in _METRICS}}


class PromptAdherenceEvaluator:
    """Score how well rendered cards adhere to the planner's per-card specification.

    For every card, three independent vision-LLM calls are made in parallel:

    - **layout** — does the render follow the requested region placement, order,
      and grouping?
    - **icons_text** — are the requested icons and text present and correct?
    - **content_fidelity** — is everything from the spec represented, with
      nothing missing and nothing hallucinated?

    Each metric returns ``score`` (1-5), ``category`` (one of ``'Fully
    Adherent'``/``'Mostly Adherent'``/``'Partially Adherent'``/``'Largely
    Non-Adherent'``/``'Non-Adherent'``, derived from the score when the model
    omits it), and ``reasoning``. ``content_fidelity`` also returns
    ``missing_aspects``/``hallucinated_aspects`` lists. Rubrics (question,
    tip, 1-5 anchors, calibration example) are defined once in ``rubrics.py``
    and formatted into each human prompt at call time.

    ``run()`` returns per-card results plus deck-level average scores.

    Parameters
    ----------
    deck : CardDeck
        The planner spec + rendered images to evaluate.
    client : Any
        An ``openai.OpenAI``-compatible client instance (caller-provided).
    model : str
        Vision-capable model identifier (default ``'gpt-4.1'``).
    card_workers : PositiveInt
        Number of cards to evaluate in parallel (default ``4``).
    experiment_name : str, optional
        Optional experiment/run label, threaded through for tracking.
    """

    @validate_call
    def __init__(
        self,
        deck: CardDeck,
        client: Any,
        model: str = 'gpt-4.1',
        card_workers: PositiveInt = 4,
        experiment_name: str | None = None,
    ) -> None:
        self.deck = deck
        self.client = client
        self.model = model
        self.card_workers = card_workers
        self.experiment_name = experiment_name

    def run(self) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=min(self.card_workers, len(self.deck.cards))) as ex:
            futures = {ex.submit(_evaluate_card, self.client, self.model, self.deck, c): c.card_id for c in self.deck.cards}
            results_by_id: dict[str, dict[str, Any]] = {}
            for fut in as_completed(futures):
                card_id = futures[fut]
                try:
                    results_by_id[card_id] = fut.result()
                except Exception as e:  # noqa: BLE001
                    _logger.warning('PromptAdherenceEvaluator: card=%s failed entirely: %s', card_id, e)
                    results_by_id[card_id] = {'card_id': card_id, '_error': str(e)}
        # preserve deck order in the output
        per_card = [results_by_id[c.card_id] for c in self.deck.cards]

        deck_averages: dict[str, float] = {}
        for m in _METRICS:
            scores = [c[m][SCORE] for c in per_card if m in c and isinstance(c[m], dict) and SCORE in c[m]]
            deck_averages[m] = round(sum(scores) / len(scores), 2) if scores else 0.0

        return {'cards': per_card, 'deck_averages': deck_averages, 'experiment_name': self.experiment_name}
