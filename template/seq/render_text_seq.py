"""Render text into a filled seq-template JSON's boxes, on top of a
finished background+icon+arrow+photo composite. Reuses
render_text_04_white.py's low-level helpers (wrap/fit_size/fit_width/
draw_block/make_font), same role-prefix grouping as render_text_hero.py /
render_text_timeline.py: node_badge_N/node_subheading_N share one uniform
size each (palette-colored per node, matching composite_seq.py's tinted
icons) and node_text_N shares its own uniform size, while the one-off title
and footer blocks are each fit to their own box.

  python schnell/seq/render_text_seq.py --base card_00_seq_composited.png \\
      --boxes card_00_seq_boxes_filled.json --out card_00_seq_final.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from render_text_04_white import (  # noqa: E402
    BODY_COLOR, HEADER_COLOR, SUBHEAD_COLOR,
    draw_block, fit_size, fit_width, make_font, px_box, text_of,
)
from spoke_palette import color_for_role  # noqa: E402

# per-group (role-prefix, after stripping trailing _N) size caps and line
# limits. color=None -> per-index palette color (ties each node's badge and
# subheading to the same tint as its icon).
HEADER_GROUPS = {
    "node_badge": (1, 26, None),
    "node_subheading": (1, 28, None),
}
TEXT_GROUPS = {
    "node_text": (2, 18),
}
# one-off (non-repeating) roles: bounded by their OWN box (both width and
# height, via fit_size) instead of the unbounded-height fit_width used for
# grouped roles.
BOOSTED_HEADER = {
    "title_kicker": (28, SUBHEAD_COLOR),
    "title_heading": (90, HEADER_COLOR),
    "title_subtitle": (44, SUBHEAD_COLOR),
    "footer_heading": (40, HEADER_COLOR),
}
BOOSTED_TEXT = {
    "footer_text": 30,
}

# roles rendered flush-LEFT to match seq.png's masthead + footer column; the
# node badges/subheadings/captions stay centered in their own columns.
LEFT_ALIGN = {"title_kicker", "title_heading", "title_subtitle",
              "footer_heading", "footer_text"}

_INDEX_RE = re.compile(r"^(.*)_(\d+)$")


def _group_of(role: str) -> str:
    m = _INDEX_RE.match(role)
    return m.group(1) if m else role


def render_text_seq(base_path: Path, boxes_path: Path, out_path: Path) -> None:
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    text_boxes = [b for b in boxes if b["type"] == "text"]
    header_boxes = [b for b in boxes if b["type"] == "header"]

    # --- text groups: uniform size within each group ---
    text_group_size = {}
    for b in text_boxes:
        group = _group_of(b["role"])
        if group not in TEXT_GROUPS:
            continue
        max_lines, _cap = TEXT_GROUPS[group]
        x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
        size = fit_width(text_of(b["label"]), "body", x1 - x0, max_lines)
        text_group_size.setdefault(group, []).append(size)

    for group, sizes in text_group_size.items():
        _max_lines, cap = TEXT_GROUPS[group]
        text_group_size[group] = min(min(sizes), cap)

    for b in text_boxes:
        role = b["role"]
        txt = text_of(b["label"])
        box = px_box(b["box_2d"], W, H)
        x0, y0, x1, y1 = box
        group = _group_of(role)

        if role in BOOSTED_TEXT:
            size = min(fit_size(txt, "body", x1 - x0, y1 - y0), BOOSTED_TEXT[role])
        elif group in TEXT_GROUPS:
            size = text_group_size[group]
        else:
            continue

        font = make_font("body", size)
        draw_block(draw, txt, font, BODY_COLOR, box,
                   halign="left" if role in LEFT_ALIGN else "center")
        print(f"  {role:20s} {size:>3}px  {txt[:44]!r}")

    # --- header groups: uniform size within each group ---
    header_group_size = {}
    for b in header_boxes:
        group = _group_of(b["role"])
        if group not in HEADER_GROUPS or b["role"] in BOOSTED_HEADER:
            continue
        max_lines, _cap, _color = HEADER_GROUPS[group]
        x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
        size = fit_width(text_of(b["label"]), "header", x1 - x0, max_lines)
        header_group_size.setdefault(group, []).append(size)

    for group, sizes in header_group_size.items():
        _max_lines, cap, _color = HEADER_GROUPS[group]
        header_group_size[group] = min(min(sizes), cap)

    for b in header_boxes:
        role, label = b["role"], b["label"]
        txt = text_of(label)
        box = px_box(b["box_2d"], W, H)
        x0, y0, x1, y1 = box
        group = _group_of(role)

        if role in BOOSTED_HEADER:
            cap, color = BOOSTED_HEADER[role]
            size = min(fit_size(txt, "header", x1 - x0, y1 - y0), cap)
            font = make_font("header", size)
        elif group in HEADER_GROUPS:
            _max_lines, _cap, color = HEADER_GROUPS[group]
            size = header_group_size[group]
            font = make_font("header", size)
            if color is None:
                color = color_for_role(role, HEADER_COLOR)
        else:
            continue

        draw_block(draw, txt, font, color, box,
                   halign="left" if role in LEFT_ALIGN else "center")
        print(f"  {role:20s} {size:>3}px  {txt[:44]!r}")

    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_seq(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
