"""Load card_XX_boxes.json into typed Box records with normalized categories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

Category = Literal["text", "visual", "graph"]

_CATEGORY_BY_TYPE: dict[str, Category] = {
    "text": "text",
    "icon": "visual",
    "image": "visual",
    "graph": "graph",
    "combined": "text",  # a synthesized statement of a multi-element fact -- treat like any other fact-bearing text
}


@dataclass
class Box:
    box_2d: tuple[int, int, int, int]  # (y1, x1, y2, x2), normalized 0-1000
    elem_type: str  # raw type from the label, e.g. "icon", "image"
    content: str
    category: Category
    px: tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel space


def split_label(label: str) -> tuple[str, str]:
    """Split "type: content" on the first ": " only (content may itself contain colons)."""
    elem_type, sep, content = label.partition(": ")
    if not sep:
        return "unknown", label.strip()
    return elem_type.strip().lower(), content.strip()


def categorize(elem_type: str) -> Category:
    return _CATEGORY_BY_TYPE.get(elem_type, "visual")


def normalize_to_px(box_2d: tuple[int, int, int, int], width: int, height: int) -> tuple[float, float, float, float]:
    y1, x1, y2, x2 = box_2d
    return (
        x1 / 1000 * width,
        y1 / 1000 * height,
        x2 / 1000 * width,
        y2 / 1000 * height,
    )


def empty_content_violations(boxes: list[Box]) -> list[dict]:
    """Boxes where the VLM located an element but failed to transcribe/describe it.

    Geometry is fine (it's not a clipping/overlap defect) but `content` is
    blank — a grounding failure that silently corrupts every downstream
    metric keyed on content (word counts read as 0, empty strings collide
    as false "duplicates", hierarchy.py misreads blank as title-like since
    it's short). Must be filtered out before those checks run, not fixed by
    them.
    """
    return [
        {"index": idx, "elem_type": b.elem_type, "box_2d": b.box_2d}
        for idx, b in enumerate(boxes)
        if b.elem_type != "unknown" and b.content == ""
    ]


def load_boxes(json_path: str | Path, image: str | Path | Image.Image) -> list[Box]:
    with open(json_path) as f:
        raw = json.load(f)

    width, height = image.size if isinstance(image, Image.Image) else Image.open(image).size

    boxes = []
    for item in raw:
        box_2d = tuple(item["box_2d"])
        elem_type, content = split_label(item["label"])
        boxes.append(
            Box(
                box_2d=box_2d,
                elem_type=elem_type,
                content=content,
                category=categorize(elem_type),
                px=normalize_to_px(box_2d, width, height),
            )
        )
    return boxes
