"""Detect text/icon/image/graph/combined bounding boxes on a card via gemini-2.5-pro
(routed through the LiteLLM proxy), save the raw JSON, and render a color-coded
overlay for visual QA.

Thin CLI wrapper around infographic_eval.detect -- see that module for the
actual detection/rendering logic (also used programmatically by
card_deck_eval.bbox_eval).

Usage: python3 scripts/detect_boxes.py data/card_02.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from infographic_eval.detect import detect_and_save


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/detect_boxes.py <image_path>")

    image_path = Path(sys.argv[1])
    stem = image_path.stem  # e.g. "card_02"
    boxes_path = image_path.parent / f"{stem}_boxes.json"
    overlay_path = image_path.parent / f"{stem}_boxes.png"

    detect_and_save(image_path, boxes_path, overlay_path)
    print(f"  saved {boxes_path}")
    print(f"  saved {overlay_path}")


if __name__ == "__main__":
    main()
