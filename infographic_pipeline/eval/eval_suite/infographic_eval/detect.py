"""Detect text/icon/image/graph/combined bounding boxes on a card via gemini-2.5-pro
(routed through the LiteLLM proxy) and render a color-coded overlay for visual QA.

Importable core of scripts/detect_boxes.py -- kept here so other code (e.g.
card_deck_eval.bbox_eval) can generate a card's boxes JSON on demand without
going through the CLI script or its sys.path hack.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from infographic_eval.llm_client import LLMClient

MODEL = "gemini-2.5-pro"

PROMPT = """Detect and label EVERY element on this card across four categories: text, icon, image, graph.
You MUST include all four categories in the output — do not omit text elements.
- text: every heading, paragraph, number, date, or label rendered as text (one box per distinct text block).
  The description MUST be the exact verbatim text as it visually appears on the card, character-for-character,
  including original capitalization and punctuation. Do NOT describe the text's role, purpose, or position
  (e.g. never write "main title", "header left", "label franchised hotels", "stat big number") — transcribe
  the actual visible characters only, as if you were doing OCR.
- icon: every small pictogram/symbol (e.g. dots, badges, logos) — here a short role/appearance description is fine.
  This INCLUDES a graph-shaped graphic that carries no actual data of its own -- e.g. a generic
  upward-trending squiggle/arrow or a few flourish bars used purely as decoration, with no numbers,
  axis, dates, or labels anywhere in or immediately next to it. If it doesn't actually convey any
  data point/insight, it's decoration, not a chart -- label it "icon: generic upward trend graphic"
  (or similar), not "graph:". Only use the "graph" category below when the visualization actually
  carries real data (numbers, percentages, named categories, dates) -- if you can't state what
  values it represents, it isn't a graph.
- image: every photo or illustration — a short description is fine.
- graph: every chart, timeline, or data visualization element that carries actual data (see the
  icon note above for the no-data/decorative case). Two different treatments depending on what
  kind of graph/diagram it is:
  1. A SMALL/SIMPLE chart with no distinct sub-facts of its own -- a line chart, a bar chart, a
     compact "10 -> 22" growth-arrow diagram -- treat it as ONE single entity: do NOT output
     separate boxes for the numbers, data points, axis labels, tick values, or other internal
     annotations that belong to that chart's own visualization. Fold all of that into ONE graph
     box whose label fully describes the chart including its key numbers, e.g. "graph: Line chart
     showing revenue growth from $3.42B (FY23 YTD Q3) to $3.97B (FY24 YTD Q3)" or "graph: Bar chart
     comparing hotel brand importance, 77% for luxury travelers vs 53% for mass travelers".
  2. A LARGE, multi-node diagram made of several distinct labeled nodes that each already get their
     own "combined" box per the patterns below (e.g. a circular diagram with 7 icon+title+
     description leadership principles arranged around a center logo, or a 5-step process-flow
     diagram) -- do NOT ALSO output one big overarching "graph" box wrapping the whole diagram.
     The individual per-node combined boxes already represent it; an extra wrapper box spanning
     all of them is redundant and should be skipped entirely. Only fall back to a single graph box
     for the diagram's own connective visual (the circle/line/arrows themselves) if that connective
     shape has no individual node structure at all.
  This does NOT apply to standalone captions that are independently meaningful facts merely
  positioned near a connective graphic rather than being data values inside it -- e.g. a timeline's
  per-milestone titles/dates/descriptions, or a process-flow diagram's named steps like "01
  DISCOVER: Customer signals and behavioral data" -- those remain their own individual text boxes
  (and get their own "combined" box per the pattern below), since each is a distinct fact, not a
  chart's internal data value.
Label each box as "<category>: <content>".

In addition to the boxes above, ALSO output one extra box of category "combined" for each of these
two cluster patterns, spanning the whole cluster and labeled with a plain-language statement of the
fact it expresses:
- An icon paired with its own stat number and caption, e.g. a trophy icon next to "59" and "Condé
  Nast Awards" -> "combined: Trophy icon illustrating 59 Condé Nast Awards".
- A marker/node on a timeline or diagram paired with its own short title/date AND the caption or
  description text directly beneath that title (e.g. a timeline dot with a "2024" date, a "Global
  Expansion" title, and a "Hundreds of hotels in 50 countries" description below it) -> "combined:
  2024 Global Expansion: Hundreds of hotels in 50 countries". The combined box's bounding region
  MUST extend down to fully cover that description text too, not just the marker/date/title -- the
  description is part of the same milestone fact, not a separate one.
This is additive -- keep emitting the icon's/marker's own box and the individual stat/caption/title
text boxes too, do not omit them in favor of the combined one. Only do this for clusters that state
a single fact together; do not merge unrelated neighboring elements, and do not merge multiple
separate milestones/stats into one combined box.

Coordinates must be normalized to 0-1000 as integers, in [ymin, xmin, ymax, xmax] order.
Identify as many objects as actually exist on the card, do not stop early.

Return a JSON object of the exact shape: {"boxes": [{"box_2d": [y1, x1, y2, x2], "label": "..."}]}."""

COLORS = {
    "text": (255, 0, 0),
    "icon": (0, 128, 255),
    "image": (0, 200, 0),
    "graph": (200, 0, 200),
    "combined": (255, 140, 0),
}

_MIME_BY_SUFFIX = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _looks_incomplete(boxes: list[dict]) -> bool:
    """The model occasionally stops generating early (finish_reason=STOP, well under
    the token budget) after only the first section of a card, always ending on a
    blank-content text box. No real card in this dataset has zero icon/image/graph
    elements, so single-category output is a reliable signal of a truncated pass.
    An empty response is the most extreme case of this and must also retry -- an
    empty category set is otherwise (falsely) not equal to {"text"}, so it would
    slip through as "complete" without this explicit check."""
    if not boxes:
        return True
    categories = {item["label"].split(":")[0].strip().lower() for item in boxes}
    return categories == {"text"}


def _validate_boxes(raw_boxes: list) -> list[dict]:
    """Unlike the Gemini Robotics-ER SDK path (response_schema with per-value min/max),
    this proxy's json_object mode only guarantees valid JSON, not a specific shape or
    coordinate range -- clip/drop malformed entries defensively instead."""
    clean = []
    for item in raw_boxes:
        if not isinstance(item, dict):
            continue
        box_2d = item.get("box_2d")
        label = item.get("label")
        if not isinstance(box_2d, list) or len(box_2d) != 4 or not isinstance(label, str):
            continue
        try:
            clipped = [max(0, min(1000, int(round(v)))) for v in box_2d]
        except (TypeError, ValueError):
            continue
        clean.append({"box_2d": clipped, "label": label})
    return clean


def detect_boxes(image_path: str | Path, max_attempts: int = 3) -> list[dict]:
    image_path = Path(image_path)
    client = LLMClient(model=MODEL, temperature=0.2, max_tokens=32768)
    mime_type = _MIME_BY_SUFFIX.get(image_path.suffix.lower(), "image/png")

    best: list[dict] = []
    for attempt in range(1, max_attempts + 1):
        try:
            parsed = client.chat_json_with_image(PROMPT, str(image_path), mime_type=mime_type)
        except json.JSONDecodeError:
            print(f"  attempt {attempt}: response truncated mid-JSON (max_tokens too low) — retrying")
            continue
        raw_boxes = parsed.get("boxes", parsed) if isinstance(parsed, dict) else parsed
        boxes = _validate_boxes(raw_boxes)
        if len(boxes) > len(best):
            best = boxes
        if not _looks_incomplete(boxes):
            return boxes
        print(f"  attempt {attempt}: incomplete ({len(boxes)} boxes, text-only) — retrying")

    print(f"  giving up after {max_attempts} attempts, using best partial result ({len(best)} boxes)")
    return best


def render_boxes(image_path: str | Path, boxes: list[dict], out_path: str | Path) -> None:
    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except Exception:
        font = ImageFont.load_default()

    for item in boxes:
        ymin, xmin, ymax, xmax = item["box_2d"]
        label = item["label"]
        cat = label.split(":")[0].strip().lower()
        color = COLORS.get(cat, (255, 165, 0))

        x0, x1 = xmin / 1000 * width, xmax / 1000 * width
        y0, y1 = ymin / 1000 * height, ymax / 1000 * height

        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        draw.text((x0 + 2, max(y0 - 14, 0)), label, fill=color, font=font)

    img.save(out_path)


def detect_and_save(image_path: str | Path, boxes_path: str | Path, overlay_path: str | Path | None = None) -> list[dict]:
    """Detect boxes for one card image, write the boxes JSON, and optionally render an overlay."""
    boxes = detect_boxes(image_path)
    with open(boxes_path, "w") as f:
        json.dump(boxes, f, indent=2)
    if overlay_path is not None:
        render_boxes(image_path, boxes, overlay_path)

    stem = Path(image_path).stem
    cats = Counter(item["label"].split(":")[0].strip().lower() for item in boxes)
    print(f"{stem}: {len(boxes)} boxes -> {dict(cats)}")
    return boxes
