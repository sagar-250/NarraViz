"""Eval suite for the output of a (planner -> image-generation) card-deck pipeline.

Given a ``CardDeck`` (a planner's per-card spec plus each card's rendered
image), this package scores:

- ``PromptAdherenceEvaluator``: layout / icons & text / content fidelity.
- ``VisualConsistencyEvaluator``: visual relevance (hallucination) / style
  consistency across the deck.
- ``BizGenSlideEvaluator``: the BizGen-paper aesthetics / prompt-following /
  style-consistency rubric, run as a single holistic judge over the whole deck.
- ``CardDeckEvalSuite``: runs all of the above together and merges results.

``loader.py`` builds a ``CardDeck`` directly from a card-image directory plus
a sibling ``layout_design_*.json`` planner spec.
"""

from card_deck_eval.data_models import CardDeck, PlannedCard

__all__ = ['CardDeck', 'PlannedCard']
