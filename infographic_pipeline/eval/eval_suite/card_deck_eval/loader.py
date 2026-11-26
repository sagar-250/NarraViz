"""Build a ``CardDeck`` directly from a card-image directory plus its sibling
``layout_design_*.json`` planner spec.

The planner spec's ``sections`` list does not share ``PlannedCard``'s field
names, and its per-section shape varies with ``layout_archetype`` (a
``hero_cover`` section looks very different from a ``timeline`` or
``dashboard`` section — see the real files under
``.../Set23_adaptive/layout_design_combined_tuned.json`` for examples). Rather
than hard-coding a mapping per archetype, this module walks each section's
JSON generically:

- any string found under an ``icon_concept``/``concept`` key becomes a
  requested icon
- every other string leaf (excluding purely structural keys) is collected as
  the card's requested text content
- ``image_prompt`` (the actual generation prompt) becomes ``requested_layout``
- ``layout_archetype`` becomes ``card_type``
- ``header.section_number`` is used to match the section to its rendered
  ``card_NN.<ext>`` image

This is a lossy, best-effort translation — it recovers a reasonable
``PlannedCard`` for scoring, not a lossless round-trip of the planner spec.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from card_deck_eval.data_models import CardDeck, PlannedCard

_IMAGE_SUFFIXES = frozenset({'.png', '.jpg', '.jpeg', '.webp'})
_ORDINAL_RE = re.compile(r'\d+')

# Keys that carry structure/metadata rather than literal planner-requested
# content — skipped by the generic text/icon walk below.
_SKIP_TEXT_KEYS = frozenset(
    {
        'layout_archetype',
        'image_prompt',
        'icon_concept',
        'concept',
        'type',
        'connector_style',
        'section_number',
    }
)
_ICON_KEYS = frozenset({'icon_concept', 'concept'})


def _walk_strings(obj: Any, on_leaf) -> None:
    """Recursively visit every (key, str_value) leaf pair in a JSON-like tree."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                on_leaf(k, v)
            else:
                _walk_strings(v, on_leaf)
    elif isinstance(obj, list):
        for item in obj:
            _walk_strings(item, on_leaf)


def _collect_icons_and_text(section: dict[str, Any]) -> tuple[list[str], str]:
    icons: list[str] = []
    text_parts: list[str] = []

    def on_leaf(key: str, value: str) -> None:
        value = value.strip()
        if not value:
            return
        if key in _ICON_KEYS:
            icons.append(value)
        elif key not in _SKIP_TEXT_KEYS:
            text_parts.append(value)

    _walk_strings(section, on_leaf)
    # de-dupe while preserving order (topic_teasers/kpi_callouts often repeat concepts)
    seen: set[str] = set()
    deduped_icons = [i for i in icons if not (i in seen or seen.add(i))]
    seen = set()
    deduped_text = [t for t in text_parts if not (t in seen or seen.add(t))]
    return deduped_icons, '. '.join(deduped_text)


def _header_of(section: dict[str, Any]) -> dict[str, Any]:
    header = section.get('header')
    return header if isinstance(header, dict) else {}


def _caption_for(section: dict[str, Any]) -> str | None:
    header = _header_of(section)
    for key in ('subtitle', 'intro', 'main_title'):
        value = header.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _ordinal_sort_key(path: Path) -> tuple[int, str]:
    match = _ORDINAL_RE.search(path.stem)
    ordinal = int(match.group()) if match else float('inf')
    return (ordinal, path.name)


def _index_images_by_ordinal(images_dir: Path) -> dict[int, Path]:
    by_ordinal: dict[int, Path] = {}
    for p in sorted(images_dir.iterdir(), key=_ordinal_sort_key):
        if p.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        match = _ORDINAL_RE.search(p.stem)
        if match:
            by_ordinal[int(match.group())] = p
    return by_ordinal


def _build_user_goal(layout_data: dict[str, Any]) -> str:
    design_system = layout_data.get('design_system') or {}
    sections = layout_data.get('sections') or []
    hero = next((s for s in sections if s.get('layout_archetype') == 'hero_cover'), None)
    title = _header_of(hero).get('main_title') if hero else None
    content_type = design_system.get('inferred_content_type')
    if title and content_type:
        return f'{title} ({content_type})'
    return title or content_type or layout_data.get('mode') or 'Infographic card deck'


def _section_to_card(section: dict[str, Any], index: int, image_path: Path) -> PlannedCard:
    header = _header_of(section)
    section_number = header.get('section_number')
    card_id = f'card_{section_number}' if section_number else f'card_{index:02d}'
    icons, requested_text = _collect_icons_and_text(section)
    return PlannedCard(
        card_id=card_id,
        card_type=section.get('layout_archetype') or 'unknown',
        requested_layout=section.get('image_prompt') or '(no layout prompt provided)',
        requested_icons=icons,
        requested_text=requested_text,
        caption=_caption_for(section),
        image_path=str(image_path),
    )


def load_layout_design_json(layout_json_path: str | Path) -> dict[str, Any]:
    path = Path(layout_json_path)
    if not path.is_file():
        raise ValueError(f'Layout design JSON not found: {path}')
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def build_card_deck(images_dir: str | Path, layout_json_path: str | Path) -> CardDeck:
    """Build a :class:`CardDeck` from a card-image directory and its planner spec.

    Parameters
    ----------
    images_dir : str | Path
        Directory containing the deck's rendered ``card_NN.<ext>`` images
        (e.g. ``.../layout_images_combined_tuned``).
    layout_json_path : str | Path
        The sibling planner-spec JSON (e.g.
        ``.../layout_design_combined_tuned.json``) containing ``design_system``
        and a ``sections`` list, one entry per card.
    """
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise ValueError(f'Card deck image directory not found: {images_dir}')

    layout_data = load_layout_design_json(layout_json_path)
    sections = layout_data.get('sections')
    if not isinstance(sections, list) or not sections:
        raise ValueError(f'No "sections" list found in layout spec: {layout_json_path}')

    images_by_ordinal = _index_images_by_ordinal(images_dir)
    if not images_by_ordinal:
        raise ValueError(f'No card images found in: {images_dir}')

    cards: list[PlannedCard] = []
    for index, section in enumerate(sections):
        header = _header_of(section)
        section_number = header.get('section_number')
        ordinal = int(section_number) if isinstance(section_number, str) and section_number.isdigit() else index
        image_path = images_by_ordinal.get(ordinal)
        if image_path is None:
            raise ValueError(
                f'No rendered image found for section {index} (section_number={section_number!r}) in {images_dir}'
            )
        cards.append(_section_to_card(section, index, image_path))

    return CardDeck(user_goal=_build_user_goal(layout_data), cards=cards)
