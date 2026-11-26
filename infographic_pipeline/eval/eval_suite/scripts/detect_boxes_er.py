"""Detect bounding boxes on a card via the actual Gemini Robotics-ER 1.6 model
(gemini-robotics-er-1.6-preview, called directly through google.genai — not the
gemini-2.5-pro/LiteLLM path used by detect_boxes.py).

Deliberately coarser-grained than detect_boxes.py: one box per icon, one box for
the page heading, one box for the subheading, and one box per other text block —
no "combined" icon+stat+caption cluster boxes, no splitting a caption into
multiple pieces.

Usage: python3 scripts/detect_boxes_er.py data/card_04.png
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

load_dotenv()

MODEL = "gemini-robotics-er-1.6-preview"

PROMPT = """Detect and label the visual elements on this infographic card. Use exactly
these six categories, and keep the boxes coarse-grained -- do not over-split:

- heading: the single main title of the card (the largest/most prominent line of
  text). There should typically be only one of these for the whole card.
- subheading: a secondary title -- either the small eyebrow/kicker line above the
  main heading, or the descriptive line directly beneath it, or a node/section's own
  short title (e.g. "Autonomy Culture", "Silcock's Journey"). There will usually be
  several of these, one per section/node.
- text: every other piece of readable text -- captions, descriptions, body copy
  (e.g. "Team members choose how to achieve goals"). Keep each distinct caption/
  paragraph as ONE box; do not split a single caption into multiple boxes line by
  line, and do not merge two separate captions into one box.
- icon: every small pictogram, symbol, or logo (e.g. the hand icon, the ladder
  icon, the globe icon, the Hilton "H" logo, or a timeline's node marker/dot/
  circle). One box per icon.
- graph: a chart, bar graph, arrow/flow diagram, or other data-visualization
  element that is NOT a step-by-step timeline -- treat it as ONE atomic box
  covering the whole chart/diagram, including any internal axis labels or values.
- step: ONLY for a timeline made of discrete sequential nodes/steps along a line
  or path. Do NOT box the timeline as one atomic graph. Instead:
    1. Box each node's marker (dot/circle/icon) as its own "icon" box.
    2. Box each step's own heading, subheading, and caption/date text as separate
       heading/subheading/text boxes, using the same rules as elsewhere on the
       card.
    3. In ADDITION to those individual boxes, add one wrapper "step" box per
       timeline step that spans that entire step -- its node marker plus its
       heading/subheading/text together -- so each step is covered by exactly
       one step box plus its individual component boxes nested inside it.

Do not create any other categories, and do not create extra "combined" or wrapper
boxes spanning an icon plus its text -- keep icon and text boxes separate. The
only wrapper boxes allowed are "step" boxes for timeline steps, as described
above.

Coordinates must be normalized to a 0-1000 scale, given as integers in
[ymin, xmin, ymax, xmax] order. Identify every element that actually exists on the
card -- do not stop early.

Label each box as "<category>: <content>", where <content> is the verbatim visible
text for heading/subheading/text boxes, or a short description for icon/graph/step
boxes."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "boxes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "box_2d": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "label": {"type": "string"},
                },
                "required": ["box_2d", "label"],
            },
        }
    },
    "required": ["boxes"],
}

COLORS = {
    "heading": (200, 0, 0),
    "subheading": (0, 100, 200),
    "text": (0, 150, 0),
    "icon": (200, 120, 0),
    "graph": (150, 0, 200),
    "step": (255, 0, 255),
}

_MIME_BY_SUFFIX = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def detect(image_path: Path) -> list[dict]:
    api_key = __import__("os").environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Set the GEMINI_API_KEY environment variable before running this script.")

    client = genai.Client(api_key=api_key)
    mime_type = _MIME_BY_SUFFIX.get(image_path.suffix.lower(), "image/png")
    image_bytes = image_path.read_bytes()

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            PROMPT,
        ],
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
        ),
    )

    parsed = json.loads(response.text)
    return parsed.get("boxes", [])


def render(image_path: Path, boxes: list[dict], out_path: Path) -> None:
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
        color = COLORS.get(cat, (128, 128, 128))

        x0, x1 = xmin / 1000 * width, xmax / 1000 * width
        y0, y1 = ymin / 1000 * height, ymax / 1000 * height

        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        draw.text((x0 + 2, max(y0 - 14, 0)), label, fill=color, font=font)

    img.save(out_path)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/detect_boxes_er.py <image_path>")

    image_path = Path(sys.argv[1])
    stem = image_path.stem
    boxes_path = image_path.parent / f"{stem}_boxes_er.json"
    overlay_path = image_path.parent / f"{stem}_boxes_er.png"

    boxes = detect(image_path)
    with open(boxes_path, "w") as f:
        json.dump(boxes, f, indent=2)

    render(image_path, boxes, overlay_path)

    from collections import Counter

    cats = Counter(item["label"].split(":")[0].strip().lower() for item in boxes)
    print(f"{stem}: {len(boxes)} boxes -> {dict(cats)}")
    print(f"  saved {boxes_path}")
    print(f"  saved {overlay_path}")


if __name__ == "__main__":
    main()
