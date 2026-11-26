"""Render bbox-only previews (rectangles + role captions, no real content)
for the parametric hero_geometry generator at a few spoke counts, plus the
real Robotics-ER-grounded 5-spoke reference, so the fixed-vs-dynamic
decision can be made by eye before building the rest of the pipeline on
top of it.

  python schnell/hero/preview_hero_bboxes.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import hero_geometry as hg

OUT_DIR = Path(__file__).parent.parent.parent / "wireframes" / "hero_geometry_previews"
W, H = hg.DEFAULT_W, hg.DEFAULT_H

_TYPE_COLORS = {"header": (30, 41, 110), "text": (6, 95, 70), "icon": (214, 168, 58)}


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


def build_contact_sheet(paths: list[Path], out_path: Path) -> None:
    thumb_w, thumb_h = 500, int(500 * H / W)
    cols = 2
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), "white")
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((thumb_w, thumb_h))
        sheet.paste(im, ((i % cols) * thumb_w, (i // cols) * thumb_h))
    sheet.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    paths = []
    for n in (3, 4, 5, 6):
        boxes = hg.generate_hero_layout(n)
        out = OUT_DIR / f"hero_preview_n{n}.png"
        render_bbox_preview(boxes, out, title=f"dynamic N={n}")
        paths.append(out)

    handplaced = hg.load_handplaced_reference()
    out = OUT_DIR / "hero_preview_handplaced5.png"
    render_bbox_preview(handplaced, out, title="Robotics-ER N=5 (reference)")
    paths.append(out)

    build_contact_sheet(paths, OUT_DIR / "hero_preview_contact_sheet.png")


if __name__ == "__main__":
    main()
