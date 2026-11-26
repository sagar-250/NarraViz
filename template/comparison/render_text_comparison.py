"""Render text into a filled comparison-template JSON's boxes, on top of a
finished background+icon+chart composite. Reuses render_text_04_white.py's
low-level helpers (wrap/fit_size/fit_width/draw_block/make_font), extended
with per-role LEFT alignment for the two comparison columns (unlike hub/
timeline, whose text is always centered) and a fixed two-color scheme (teal
left / maroon right, matching composite_comparison.py's LEFT_COLOR/
RIGHT_COLOR) instead of per-index palette cycling.

  python schnell/render_text_comparison.py --base card_03_comparison_composited.png \\
      --boxes card_03_comparison_boxes_filled.json --out card_03_comparison_final.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from render_text_04_white import (  # noqa: E402
    BODY_COLOR, FONT_AXES, FONT_FILES, HEADER_COLOR, MIN_SIZE, PAD, SUBHEAD_COLOR,
    draw_block, fit_size, fit_width, make_font, px_box, text_of,
)

from composite_comparison import LEFT_COLOR, RIGHT_COLOR
from spoke_palette import color_for_role  # per-index stat colors, same as dashboard
from accent_color import heading_color_for  # noqa: E402

# --- match the DASHBOARD's typography: override the shared Playfair(serif)/
# OpenSans fonts with Arial Bold (headers/numbers) + Arial Regular (body), the
# same swap render_text_dashboard.py does. Mutating the shared FONT_FILES/
# FONT_AXES dicts is safe -- each template renders in its own process. ---
_ARIAL_BOLD = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Bold.ttf")
_ARIAL_REGULAR = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Regular.ttf")
FONT_FILES["header"] = _ARIAL_BOLD
FONT_FILES["body"] = _ARIAL_REGULAR
FONT_AXES["header"] = []
FONT_AXES["body"] = []
BODY_COLOR = (0, 0, 0)   # dashboard uses pure black body text

_BANNER_GOLD = (214, 168, 58)
_BANNER_TEAL = (16, 74, 70)      # card_03's dark-teal banner heading

# per-group (role-prefix, after stripping trailing _N) size caps and line limits
HEADER_GROUPS = {
    # role_prefix: (max_lines, size_cap, color)
    "left_row_heading": (2, 22, LEFT_COLOR),
    "right_row_heading": (2, 22, RIGHT_COLOR),
    "stat_number": (1, 44, HEADER_COLOR),
    "chart_title": (2, 19, HEADER_COLOR),
}
TEXT_GROUPS = {
    "left_row_text": (2, 16),
    "right_row_text": (2, 16),
    "stat_label": (2, 16),
    # last chart slot rendered as an icon + fact sentence instead of a bar
    # chart (see fill_comparison_content.py/comparison_geometry.chart_fact_sub_boxes) --
    # more lines than the other text groups since it carries a full sentence
    # alone, with no separate number above it.
    "chart_fact_text": (4, 18),
}
# one-off (non-repeating) header roles: bounded by their OWN box (both width
# and height, via fit_size) instead of the unbounded-height fit_width used
# for grouped roles
BOOSTED_HEADER = {
    "title_kicker": (30, SUBHEAD_COLOR),
    "col_left_header": (30, LEFT_COLOR),
    "col_right_header": (30, RIGHT_COLOR),
    "banner_heading": (40, _BANNER_TEAL),
}
# one-off (non-repeating) text roles: bounded by their OWN box
BOOSTED_TEXT = {
    "title_subtitle": 23,
    "banner_text": 30,
}
# these role-groups hug the left edge of their box (icon-then-text rows),
# instead of the centered alignment used everywhere else in this template
LEFT_ALIGN_GROUPS = {"left_row_heading", "left_row_text", "right_row_heading", "right_row_text"}

_INDEX_RE = re.compile(r"^(.*)_(\d+)$")


def _group_of(role: str) -> str:
    m = _INDEX_RE.match(role)
    return m.group(1) if m else role


def render_text_comparison(base_path: Path, boxes_path: Path, out_path: Path,
                           accent: str | None = None) -> None:
    head_color = heading_color_for(accent, HEADER_COLOR)  # darkened accent, shares banner hue
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    text_boxes = [b for b in boxes if b["type"] == "text"]
    header_boxes = [b for b in boxes if b["type"] == "header"]

    # --- body/text groups: uniform size within each group ---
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
        halign = "left" if group in LEFT_ALIGN_GROUPS else "center"
        line_spacing = 0.85 if group in ("left_row_text", "right_row_text") else 1.0
        draw_block(draw, txt, font, BODY_COLOR, box, halign=halign, line_spacing=line_spacing)
        print(f"  {role:22s} {size:>3}px  {txt[:44]!r}")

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

        if role == "title_heading":
            size = fit_size(txt, "header", x1 - x0, y1 - y0)
            font = make_font("header", size)
            color = head_color
        elif role in BOOSTED_HEADER:
            cap, color = BOOSTED_HEADER[role]
            # the bottom-banner heading sits on the banner's cream field, which
            # is tinted to the chosen color -> match the heading hue to it.
            if role == "banner_heading" and accent:
                color = head_color
            size = min(fit_size(txt, "header", x1 - x0, y1 - y0), cap)
            font = make_font("header", size)
        elif group in HEADER_GROUPS:
            _max_lines, _cap, color = HEADER_GROUPS[group]
            if group == "stat_number":
                color = color_for_role(role, color)   # per-index color, matches dashboard
            size = header_group_size[group]
            font = make_font("header", size)
        else:
            continue

        halign = "left" if group in LEFT_ALIGN_GROUPS else "center"
        # heading is top-valigned so it hugs the kicker above it (small gap)
        valign = "top" if role == "title_heading" else "center"
        draw_block(draw, txt, font, color, box, halign=halign, valign=valign)
        print(f"  {role:22s} {size:>3}px  {txt[:44]!r}")

    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_comparison(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
