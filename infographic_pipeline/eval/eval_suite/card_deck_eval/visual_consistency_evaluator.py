"""VisualConsistencyEvaluator — per-card relevance/hallucination + deck-level style consistency."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.resources import files as _res_files
from typing import Any

from pydantic import PositiveInt, validate_call

from card_deck_eval._utils import (
    chat,
    encode_image,
    format_card_pairs,
    multi_image_message,
    parse_json_response,
    shape_metric_result,
    single_image_message,
)
from card_deck_eval.constants import (
    CAPTION,
    CARD_PAIRS,
    CARD_TYPE,
    NUM_CARDS,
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

_RELEVANCE_SYSTEM = (_PROMPTS / 'relevance_system.txt').read_text(encoding='utf-8')
_RELEVANCE_HUMAN = (_PROMPTS / 'relevance_human.txt').read_text(encoding='utf-8')
_STYLE_SYSTEM = (_PROMPTS / 'style_consistency_system.txt').read_text(encoding='utf-8')
_STYLE_HUMAN = (_PROMPTS / 'style_consistency_human.txt').read_text(encoding='utf-8')


def _fmt_caption(caption: str | None) -> str:
    return caption.strip() if caption and caption.strip() else '(none provided)'


def _score_relevance(client: Any, model: str, card: PlannedCard) -> dict[str, Any]:
    try:
        image_b64, mime = encode_image(card.image_path)
    except OSError as e:
        return {'card_id': card.card_id, SCORE: 3, 'reasoning': f'Image read failed: {e}'}

    human = _RELEVANCE_HUMAN.format(
        **{
            CARD_TYPE: card.card_type,
            CAPTION: _fmt_caption(card.caption),
            REQUESTED_TEXT: card.requested_text or '(none specified)',
            RUBRIC_BLOCK: format_rubric_block('relevance'),
        }
    )
    raw = chat(client, model, _RELEVANCE_SYSTEM, single_image_message(image_b64, mime, human), temperature=_TEMP, max_tokens=512)
    return {'card_id': card.card_id, **shape_metric_result(parse_json_response(raw), raw_fallback=raw)}


def _score_style_consistency(client: Any, model: str, deck: CardDeck) -> dict[str, Any]:
    images: list[tuple[str, str]] = []
    captions: list[str] = []
    unreadable: list[str] = []
    for card in deck.cards:
        try:
            images.append(encode_image(card.image_path))
            captions.append(_fmt_caption(card.caption))
        except OSError as e:
            unreadable.append(f'{card.card_id}: {e}')
    if unreadable:
        return {SCORE: 3, 'reasoning': f'Could not read image(s): {"; ".join(unreadable)}'}

    card_pairs_block = format_card_pairs([(c.card_type, _fmt_caption(c.caption)) for c in deck.cards])

    human = _STYLE_HUMAN.format(
        **{
            USER_GOAL: deck.user_goal,
            NUM_CARDS: len(deck.cards),
            CARD_PAIRS: card_pairs_block,
            RUBRIC_BLOCK: format_rubric_block('style_consistency'),
        }
    )
    content = multi_image_message(images, human, captions)
    raw = chat(client, model, _STYLE_SYSTEM, content, temperature=_TEMP, max_tokens=768)
    return shape_metric_result(parse_json_response(raw), raw_fallback=raw)


class VisualConsistencyEvaluator:
    """Score visual relevance (per card) and style consistency (across the deck).

    - **relevance** — per-card vision-LLM call checking that every visual
      element (icon, illustration, imagery) is topically related to the card,
      flagging random/hallucinated visuals independent of the text spec.
    - **style_consistency** — a single vision-LLM call over every card image in
      the deck at once, judging palette, icon/illustration style, typography,
      and layout-language consistency.

    Both metrics return ``score`` (1-5), ``category`` (derived from score when
    the model omits it), and ``reasoning``. Rubrics live in ``rubrics.py`` and
    are formatted into each human prompt at call time. The deck-level card
    listing used in the style-consistency prompt is built with
    ``format_card_pairs``.

    ``run()`` returns per-card relevance results, a deck-level relevance
    average, and one deck-level style-consistency result.

    Parameters
    ----------
    deck : CardDeck
        The rendered cards to evaluate (spec fields beyond caption/text are
        unused by this evaluator).
    client : Any
        An ``openai.OpenAI``-compatible client instance (caller-provided).
    model : str
        Vision-capable model identifier (default ``'gpt-4.1'``).
    card_workers : PositiveInt
        Number of cards to evaluate relevance for in parallel (default ``4``).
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
        relevance_by_id: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(self.card_workers, len(self.deck.cards))) as ex:
            futures = {ex.submit(_score_relevance, self.client, self.model, c): c.card_id for c in self.deck.cards}
            for fut in as_completed(futures):
                card_id = futures[fut]
                try:
                    relevance_by_id[card_id] = fut.result()
                except Exception as e:  # noqa: BLE001
                    _logger.warning('VisualConsistencyEvaluator: relevance failed for card=%s: %s', card_id, e)
                    relevance_by_id[card_id] = {'card_id': card_id, SCORE: 3, 'reasoning': f'Failed: {e}'}

        relevance_results = [relevance_by_id[c.card_id] for c in self.deck.cards]
        relevance_scores = [r[SCORE] for r in relevance_results]
        relevance_avg = round(sum(relevance_scores) / len(relevance_scores), 2) if relevance_scores else 0.0

        try:
            style_result = _score_style_consistency(self.client, self.model, self.deck)
        except Exception as e:  # noqa: BLE001
            _logger.warning('VisualConsistencyEvaluator: style_consistency failed: %s', e)
            style_result = {SCORE: 3, 'reasoning': f'Failed: {e}'}

        return {
            'relevance': {'cards': relevance_results, 'deck_average': relevance_avg},
            'style_consistency': style_result,
            'experiment_name': self.experiment_name,
        }
