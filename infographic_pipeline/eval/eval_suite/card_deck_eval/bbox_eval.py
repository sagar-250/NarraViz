"""Bbox-based per-card metrics (geometry/density/readability/flow/rendering/groups)
for a CardDeck, generating each card's boxes JSON on demand via a VLM grounding
pass when one doesn't already exist next to the rendered image.

This is the same analysis as evaluate_card.py, just:
- driven off a CardDeck's PlannedCard list instead of a single (boxes.json,
  image) pair on the CLI, and
- self-sufficient about box detection (evaluate_card.py assumes boxes.json
  already exists; here we call infographic_eval.detect to create it when
  missing, and cache it next to the image for reruns).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

from card_deck_eval.data_models import CardDeck, PlannedCard
from infographic_eval.density import analyze_density
from infographic_eval.detect import detect_and_save
from infographic_eval.flow import analyze_flow, build_flow_boxes, compute_excluded_indices
from infographic_eval.geometry import analyze_geometry
from infographic_eval.llm_client import LLMClient
from infographic_eval.parse import empty_content_violations, load_boxes
from infographic_eval.readability import analyze_readability
from infographic_eval.rendering import analyze_rendering

_logger = logging.getLogger(__name__)


def boxes_path_for(image_path: str | Path) -> Path:
    image_path = Path(image_path)
    return image_path.parent / f"{image_path.stem}_boxes.json"


def ensure_boxes(image_path: str | Path, force_detect: bool = False) -> Path:
    """Return the path to image_path's boxes JSON, generating it via a VLM
    grounding pass if it doesn't already exist (or force_detect is set)."""
    image_path = Path(image_path)
    boxes_path = boxes_path_for(image_path)
    if boxes_path.is_file() and not force_detect:
        return boxes_path
    overlay_path = image_path.parent / f"{image_path.stem}_boxes.png"
    detect_and_save(image_path, boxes_path, overlay_path)
    return boxes_path


def evaluate_card_bbox(image_path: str | Path, force_detect: bool = False) -> dict[str, Any]:
    """Run the full bbox-based metric suite for one card image."""
    image_path = Path(image_path)
    boxes_path = ensure_boxes(image_path, force_detect=force_detect)

    image = Image.open(image_path)
    width, height = image.size
    boxes = load_boxes(boxes_path, image)

    llm_client = LLMClient()
    excluded = compute_excluded_indices(boxes, image_path, llm_client)

    geometry = analyze_geometry(boxes, width, height)
    density = analyze_density(boxes, width, height, excluded)
    readability = analyze_readability(boxes, excluded=excluded)
    flow_boxes = build_flow_boxes(boxes, excluded)
    flow, groups = analyze_flow(flow_boxes, width, height, llm_client, excluded=excluded)
    rendering = analyze_rendering(boxes, image)

    return {
        "boxes_path": str(boxes_path),
        "num_boxes": len(boxes),
        "empty_content_violations": empty_content_violations(boxes),
        "geometry": asdict(geometry),
        "density": asdict(density),
        "readability": asdict(readability),
        "flow": asdict(flow),
        "groups": asdict(groups),
        "rendering": asdict(rendering),
    }


def _evaluate_one(card: PlannedCard, force_detect: bool) -> dict[str, Any]:
    return evaluate_card_bbox(card.image_path, force_detect=force_detect)


def run_bbox_eval_suite(deck: CardDeck, force_detect: bool = False, card_workers: int = 4) -> dict[str, Any]:
    """Run evaluate_card_bbox over every card in the deck in parallel.

    Returns {card_id: <per-card report, or {'_error': ...} on failure>}.
    """
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(card_workers, len(deck.cards))) as ex:
        futures = {ex.submit(_evaluate_one, card, force_detect): card.card_id for card in deck.cards}
        for fut in as_completed(futures):
            card_id = futures[fut]
            try:
                results[card_id] = fut.result()
            except Exception as e:  # noqa: BLE001
                _logger.warning("run_bbox_eval_suite: card=%s failed: %s", card_id, e)
                results[card_id] = {"_error": str(e)}

    return {card.card_id: results[card.card_id] for card in deck.cards}
