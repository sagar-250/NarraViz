"""Render bbox-only previews (rectangles + role captions, no real content)
for the parametric dashboard_geometry generator at a few step counts, so
fractions can be calibrated by eye against ../../info.png before building
the rest of the pipeline on top of it. No hand-placed ER reference exists
for info.png (unlike hero/comparison/hub), so this only renders the
generated layouts.

  python schnell/dashboard/preview_dashboard_bboxes.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import dashboard_geometry as dg

OUT_DIR = Path(__file__).parent.parent.parent / "wireframes" / "dashboard_geometry_previews"
W, H = dg.DEFAULT_W, dg.DEFAULT_H

_TYPE_COLORS = {"header": (30, 41, 110), "text": (6, 95, 70), "icon": (214, 168, 58),
                "graph": (170, 40, 140)}


def render_bbox_preview(boxes: list[dict], out_path: Path, W: int = W, H: int = H, title: str = "") -> None:
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("Arial.ttf", 11)
        title_font = ImageFont.truetype("Arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    for b in boxes:
        ymin, xmin, ymax, xmax = b["box_2d"]
        x0, y0, x1, y1 = xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H
        color = _TYPE_COLORS.get(b["type"], (80, 80, 80))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        draw.text((x0 + 2, y0 + 1), b["role"], fill=color, font=font)

    if title:
        draw.text((12, H - 30), title, fill=(0, 0, 0), font=title_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"saved {out_path}  ({len(boxes)} boxes)")


def main() -> None:
    # the step row is a fixed 6-circle ribbon asset now, so there's only one
    # legal step count to preview
    boxes = dg.generate_dashboard_layout(dg.N_STEPS)
    out = OUT_DIR / f"dashboard_preview_n{dg.N_STEPS}.png"
    render_bbox_preview(boxes, out, title=f"N={dg.N_STEPS} (ribbon-locked)")


if __name__ == "__main__":
    main()
