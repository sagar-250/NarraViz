"""Data models shared by the card-deck evaluators.

A ``CardDeck`` represents one end-to-end planner run: a user goal plus the ordered
list of cards the planner specified, each paired with the image the generation
model actually rendered for it. Evaluators in this package compare the planner's
*intent* (layout, icons, text, caption) against the *rendered image* to score
adherence, hallucination, and cross-card consistency.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PlannedCard(BaseModel):
    """A single card as specified by the planner, paired with its rendered image.

    Attributes
    ----------
    card_id : str
        Stable identifier for the card (e.g. ``'card_03'``), used to correlate
        per-card results back to the deck.
    card_type : str
        The planner's card type/template label (e.g. ``'stat_callout'``,
        ``'comparison'``, ``'process_step'``).
    requested_layout : str
        Free-text description of the layout the planner asked for (region
        placement, ordering, grouping, connectors, etc).
    requested_icons : list[str]
        The icon(s)/visual concepts the planner specified for this card.
        Empty list if the card has no icon requirement.
    requested_text : str
        The literal text content the planner specified should appear on the card.
    caption : str | None
        Optional short natural-language summary of the card's intended content.
        Used as extra context for evaluators (mirrors the BizGen paper's
        per-slide caption input).
    image_path : str
        Path to the rendered card image (the image-generation model's output).
    """

    card_id: str
    card_type: str
    requested_layout: str
    requested_icons: list[str] = Field(default_factory=list)
    requested_text: str = ''
    caption: str | None = None
    image_path: str

    @field_validator('card_id', 'card_type', 'requested_layout', 'image_path')
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('field must not be blank')
        return v


class CardDeck(BaseModel):
    """A full set of planner-produced cards, evaluated together as one deck.

    Attributes
    ----------
    user_goal : str
        The original user goal/prompt the planner was trying to satisfy.
    cards : list[PlannedCard]
        The ordered cards making up the deck. Order matters for layout and
        flow-related judgments.
    """

    user_goal: str
    cards: list[PlannedCard]

    @field_validator('cards')
    @classmethod
    def _non_empty(cls, v: list[PlannedCard]) -> list[PlannedCard]:
        if not v:
            raise ValueError('cards must contain at least one PlannedCard')
        return v
