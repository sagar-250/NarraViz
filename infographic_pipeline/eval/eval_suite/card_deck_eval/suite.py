"""CardDeckEvalSuite — runs Prompt Adherence, Visual Consistency, and the BizGen
holistic judge together over one CardDeck and merges the results.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from pydantic import PositiveInt, validate_call

from card_deck_eval.bizgen_evaluator import BizGenSlideEvaluator
from card_deck_eval.data_models import CardDeck
from card_deck_eval.prompt_adherence_evaluator import PromptAdherenceEvaluator
from card_deck_eval.visual_consistency_evaluator import VisualConsistencyEvaluator

_logger = logging.getLogger(__name__)


def _run_evaluator(evaluator: Any) -> dict[str, Any]:
    return evaluator.run()


class CardDeckEvalSuite:
    """Run the full card-deck eval suite (prompt adherence, visual consistency,
    BizGen holistic judge) in parallel and merge into one result.

    Parameters
    ----------
    deck : CardDeck
        The planner spec + rendered images to evaluate.
    client : Any
        An ``openai.OpenAI``-compatible client instance (caller-provided).
    model : str
        Vision-capable model identifier, used by all three sub-evaluators
        (default ``'gpt-4.1'``).
    card_workers : PositiveInt
        Per-evaluator parallelism across cards (default ``4``).
    experiment_name : str, optional
        Optional experiment/run label, passed through to every sub-evaluator.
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
        sub_evaluators: dict[str, Any] = {
            'prompt_adherence': PromptAdherenceEvaluator(
                deck=self.deck,
                client=self.client,
                model=self.model,
                card_workers=self.card_workers,
                experiment_name=self.experiment_name,
            ),
            'visual_consistency': VisualConsistencyEvaluator(
                deck=self.deck,
                client=self.client,
                model=self.model,
                card_workers=self.card_workers,
                experiment_name=self.experiment_name,
            ),
            'bizgen': BizGenSlideEvaluator(
                deck=self.deck, client=self.client, model=self.model, experiment_name=self.experiment_name
            ),
        }

        results: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=len(sub_evaluators)) as ex:
            futures = {ex.submit(_run_evaluator, ev): key for key, ev in sub_evaluators.items()}
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    results[key] = fut.result()
                except Exception as e:  # noqa: BLE001
                    _logger.warning('CardDeckEvalSuite: sub-evaluator=%s failed: %s', key, e)
                    results[key] = {'_error': str(e)}

        return results
