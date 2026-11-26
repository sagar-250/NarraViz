"""Render text into the redesigned hub-template JSON's boxes, on top of the
finished background+orb+badges composite (composite_hub.py).

Reuses render_text_04_white.py's low-level helpers but, like the timeline
renderer, sizes several independent repeating GROUPS uniformly (spoke
subheadings, spoke texts, stat numbers, stat labels) plus a handful of
one-off boosted elements (kicker, heading, subtitle, orb label, banner).

Per-item colors (spoke subheadings, stat numbers) come from spoke_palette so
each badge and its own label share a color. The orb label renders WHITE
(it sits on the blue sphere).

  python render_text_hub.py --base card_04_hub_composited.png \\
      --boxes card_04_boxes_filled.json --out card_04_hub_final.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from render_text_04_white import (  # noqa: E402
    BODY_COLOR, HEADER_COLOR, SUBHEAD_COLOR, FONT_AXES, FONT_FILES,
    draw_block, fit_size, fit_width, make_font, px_box, text_of,
)
from spoke_palette import STAT_PALETTE, color_for_role  # noqa: E402
from accent_color import heading_color_for  # noqa: E402

# This template renders in Arial (matching the dashboard template): Arial Bold
# for headers and body, Arial Regular for the subtitle only. Mutating the shared
# FONT_FILES/FONT_AXES is process-local (each render is its own process), so it
# never leaks into templates that keep the Playfair/Open Sans default.
_ARIAL_BOLD = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Bold.ttf")
_ARIAL_REGULAR = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Regular.ttf")
FONT_FILES["header"] = _ARIAL_BOLD
FONT_FILES["body"] = _ARIAL_BOLD
FONT_AXES["header"] = []
FONT_AXES["body"] = []
REGULAR_ROLES = {"title_subtitle"}   # rendered in lighter Arial Regular

# Text styling mirrors the timeline template: gold/bronze kicker (SUBHEAD_COLOR),
# navy heading (HEADER_COLOR), near-black body/subtitle (BODY_COLOR).
KICKER_COLOR = SUBHEAD_COLOR       # warm gold eyebrow, as in the timeline title
SUBTITLE_COLOR = BODY_COLOR        # subtitle in body near-black, as in the timeline
SPOKE_TEXT_COLOR = BODY_COLOR      # spoke / stat-label body copy
BANNER_HEAD_COLOR = (30, 41, 110)  # navy banner heading
WHITE = (255, 255, 255)

# grouped headers: uniform size within the group -> (max_lines, cap, color)
# color None => per-index palette color
HEADER_GROUPS = {
    "spoke_subheading": (2, 23, None),
    "stat_number": (1, 32, None),
}
# one-off headers sized by WIDTH (1-2 lines, own box) -> (max_lines, cap, color, align)
WIDTH_HEADERS = {
    "title_subheading": (1, 26, KICKER_COLOR, "center"),
    "title_heading": (1, 48, HEADER_COLOR, "center"),
    "closing_subheading": (1, 38, BANNER_HEAD_COLOR, "center"),
}
# one-off headers sized by fit_size (bounded by own box height) -> (cap, color, align)
# hub_text sits below the big central icon on the plain background (no orb),
# so it renders navy, not white.
FITSIZE_HEADERS = {
    "hub_text": (26, HEADER_COLOR, "center"),
}
# grouped body text: uniform size within the group -> (max_lines, cap, color)
TEXT_GROUPS = {
    "spoke_text": (2, 18, SPOKE_TEXT_COLOR),
    "stat_label": (2, 17, SPOKE_TEXT_COLOR),
}
# one-off body text sized by width -> (max_lines, cap, color, align)
WIDTH_TEXT = {
    "title_subtitle": (2, 24, SUBTITLE_COLOR, "center"),
    "closing_text": (2, 24, BODY_COLOR, "center"),
}
# roles (by group prefix) drawn flush-left instead of centered
LEFT_ALIGNED_GROUPS = {"spoke_subheading", "spoke_text", "stat_number", "stat_label"}

_INDEX_RE = re.compile(r"^(.*)_(\d+)$")


def _group_of(role: str) -> str:
    m = _INDEX_RE.match(role)
    return m.group(1) if m else role


def _align(role: str) -> str:
    return "left" if _group_of(role) in LEFT_ALIGNED_GROUPS else "center"


def render_text_hub(base_path: Path, boxes_path: Path, out_path: Path,
                    accent: str | None = None) -> None:
    head_color = heading_color_for(accent)   # darkened accent of the chosen color
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    text_boxes = [b for b in boxes if b["type"] == "text"]
    header_boxes = [b for b in boxes if b["type"] == "header"]

    # --- uniform size per grouped body-text group ---
    # Store each box's own fit, then set the group size from the SECOND-smallest
    # (dropping one low outlier) so a single over-long entry can't crush the whole
    # group; each box is still clamped to its own fit at draw time, so that long
    # entry simply renders a little smaller on its own instead.
    text_box_fit = {}
    text_group_fits = {}
    for b in text_boxes:
        g = _group_of(b["role"])
        if g not in TEXT_GROUPS:
            continue
        max_lines, _cap, _color = TEXT_GROUPS[g]
        x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
        f = fit_width(text_of(b["label"]), "body", x1 - x0, max_lines)
        text_box_fit[b["role"]] = f
        text_group_fits.setdefault(g, []).append(f)
    text_group_size = {}
    for g, fits in text_group_fits.items():
        s = sorted(fits)
        base = s[1] if len(s) >= 3 else s[0]
        text_group_size[g] = min(base, TEXT_GROUPS[g][1])

    for b in text_boxes:
        role, g = b["role"], _group_of(b["role"])
        if g == "spoke_text":
            continue   # drawn in the chained spoke pass below (paired to its heading)
        txt = text_of(b["label"])
        box = px_box(b["box_2d"], W, H)
        x0, y0, x1, y1 = box
        use_regular = role in REGULAR_ROLES
        if use_regular:
            prev_file, prev_axes = FONT_FILES["body"], FONT_AXES["body"]
            FONT_FILES["body"], FONT_AXES["body"] = _ARIAL_REGULAR, []
        if role in WIDTH_TEXT:
            max_lines, cap, color, align = WIDTH_TEXT[role]
            size = min(fit_width(txt, "body", x1 - x0, max_lines), cap)
        elif g in TEXT_GROUPS:
            size = min(text_group_size[g], text_box_fit.get(role, text_group_size[g]))
            color, align = TEXT_GROUPS[g][2], _align(role)
        else:
            if use_regular:
                FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes
            continue
        draw_block(draw, txt, make_font("body", size), color, box, halign=align)
        print(f"  {role:20s} {size:>3}px  {txt[:42]!r}")
        if use_regular:
            FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes

    # --- uniform size per grouped header group ---
    header_group_size = {}
    for b in header_boxes:
        g = _group_of(b["role"])
        if g not in HEADER_GROUPS:
            continue
        max_lines, _cap, _color = HEADER_GROUPS[g]
        x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
        header_group_size.setdefault(g, []).append(fit_width(text_of(b["label"]), "header", x1 - x0, max_lines))
    for g, sizes in header_group_size.items():
        header_group_size[g] = min(min(sizes), HEADER_GROUPS[g][1])

    for b in header_boxes:
        role, g = b["role"], _group_of(b["role"])
        if g == "spoke_subheading":
            continue   # drawn in the chained spoke pass below (paired to its text)
        txt = text_of(b["label"])
        box = px_box(b["box_2d"], W, H)
        x0, y0, x1, y1 = box
        if role in WIDTH_HEADERS:
            max_lines, cap, color, align = WIDTH_HEADERS[role]
            if role == "title_heading":
                color = head_color   # darkened accent of the card's chosen color
            size = min(fit_width(txt, "header", x1 - x0, max_lines), cap)
        elif role in FITSIZE_HEADERS:
            cap, color, align = FITSIZE_HEADERS[role]
            size = min(fit_size(txt, "header", x1 - x0, y1 - y0), cap)
        elif g in HEADER_GROUPS:
            size = header_group_size[g]
            align = _align(role)
            color = HEADER_GROUPS[g][2]
            if color is None:
                pal = STAT_PALETTE if g == "stat_number" else None
                color = color_for_role(role, HEADER_COLOR, palette=pal)
        else:
            continue
        draw_block(draw, txt, make_font("header", size), color, box, halign=align)
        print(f"  {role:20s} {size:>3}px  {txt[:42]!r}")

    # --- spoke subheading + text, CHAINED per spoke so a 2-line subheading
    # pushes its text DOWN instead of overflowing its short (~1.5-line) box onto
    # the text below it. Draw the subheading top-anchored at its box top, then
    # the text top-anchored just under the subheading's ACTUAL ink bottom (never
    # higher than its own box top). Uses the uniform group sizes computed above. ---
    by_role = {b["role"]: b for b in boxes}
    sub_size = header_group_size.get("spoke_subheading")
    txt_size = text_group_size.get("spoke_text")
    if sub_size and txt_size:
        sub_font, txt_font = make_font("header", sub_size), make_font("body", txt_size)
        _CHAIN_GAP = int(0.006 * H)
        i = 0
        while f"spoke_subheading_{i}" in by_role:
            sb = by_role[f"spoke_subheading_{i}"]
            sx0, sy0, sx1, sy1 = px_box(sb["box_2d"], W, H)
            scolor = color_for_role(sb["role"], HEADER_COLOR)
            ink = draw_block(draw, text_of(sb["label"]), sub_font, scolor,
                             (sx0, sy0, sx1, sy1), halign="left", valign="top")
            tb = by_role.get(f"spoke_text_{i}")
            if tb is not None:
                tx0, ty0, tx1, ty1 = px_box(tb["box_2d"], W, H)
                top = max(ty0, (ink if ink is not None else sy1) + _CHAIN_GAP)
                # generous bottom so a 2-line body isn't clipped by its short box
                draw_block(draw, text_of(tb["label"]), txt_font, SPOKE_TEXT_COLOR,
                           (tx0, top, tx1, top + 4 * txt_size), halign="left", valign="top")
            i += 1

    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_hub(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
