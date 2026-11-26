"""Render text into a filled tree-template JSON's boxes, on top of a
finished background+icon composite. Reuses render_text_04_white.py's
low-level helpers (wrap/fit_size/fit_width/draw_block/make_font), matching
render_text_timeline.py's per-group-size approach: several independent
repeating groups (step titles, step details, child subheadings, child text)
each get ONE uniform size taken from their most-constrained member, exactly
like timeline's timeline_title/timeline_detail/stat_label groups -- so the
whole card reads as one type system rather than each box auto-fitting alone.

The child roles are DOUBLE-indexed (child_<field>_<step>_<child>); `_group_of`
strips every trailing `_<n>` so both indices collapse to one shared group
(all children share a size), but COLOR is still resolved from the role
itself via `_branch_color`, which keys off the FIRST index (the parent step)
so each child tints to match its own branch, not its sibling slot.

  python render_text_tree.py --base card_00_tree_composited.png \\
      --boxes card_00_tree_boxes_filled.json --out card_00_tree_final.png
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
from spoke_palette import color_for_role  # noqa: E402
from accent_color import heading_color_for  # noqa: E402

from composite_tree import _branch_color  # noqa: E402

# Arial Bold for headers and body, Arial Regular for the subtitle only --
# matches every other actively-maintained template (hub/timeline/dashboard/
# comparison), all of which override the render_text_04_white.py default
# (Playfair/Open Sans) the same way. Mutating the shared FONT_FILES/FONT_AXES
# is process-local (each render is its own process), so it never leaks.
_ARIAL_BOLD = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Bold.ttf")
_ARIAL_REGULAR = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Regular.ttf")
FONT_FILES["header"] = _ARIAL_BOLD
FONT_FILES["body"] = _ARIAL_BOLD
FONT_AXES["header"] = []
FONT_AXES["body"] = []
REGULAR_ROLES = {"title_subtitle", "banner_text"}   # rendered in lighter Arial Regular

# The closing banner sits on composite_tree's SOLID colored band, so its text
# is light-on-dark (matching the card_05 reference): a gold heading over white
# body copy, not the navy-on-pale of the earlier pale-panel treatment.
BANNER_HEADING_COLOR = (214, 178, 95)   # gold, matches composite_tree._GOLD
BANNER_TEXT_COLOR = (245, 247, 250)     # near-white

# group (role with ALL trailing "_<digits>" stripped) -> (max_lines, size
# cap, color). None color -> per-BRANCH palette color (see _branch_color /
# spoke_palette.color_for_role below), so a double-indexed child role like
# child_subheading_1_2 colors by its parent step (1), not its child slot (2).
HEADER_GROUPS = {
    "step_title": (2, 24, None),           # None -> palette color, own index IS the step
    "child_subheading": (2, 22, None),     # None -> branch color (first index, via _branch_color)
    "banner_heading": (1, 38, BANNER_HEADING_COLOR),
}
TEXT_GROUPS = {
    "step_text": (2, 20),
    "child_text": (3, 18),
}
# one-off (non-repeating) roles: sized by WIDTH on a bounded number of lines,
# not by fit_size against the box height (several of these sit in thin
# bands) -- mirrors render_text_timeline.py's WIDTH_SIZED_TEXT/HEADER_GROUPS
# "boosted" entries.
TITLE_HEADING_CAP = 52
TITLE_KICKER_CAP = 24
WIDTH_SIZED_TEXT = {
    # ONE line, shrink-to-fit-width: the subtitle box is a thin band directly
    # above the timeline row, so a 2nd wrapped line grows down INTO the step
    # icons (draw_block centres on the box). One line at a capped size can only
    # shrink, never overflow vertically -- and the card_05 reference subtitle
    # is a single line anyway.
    "title_subtitle": (1, 24),
    "banner_text": (2, 30),
}

#: Roles drawn flush to their box's left edge instead of centred -- the title
#: block (kicker/heading/subtitle) and the closing banner (heading/text) each
#: share one left edge in the card_05 reference (see tree_geometry.py's
#: comments), unlike the centered per-milestone/per-child captions.
LEFT_ALIGNED = {"title_kicker", "title_heading", "title_subtitle",
                "banner_heading", "banner_text"}

#: strips EVERY trailing "_<digits>" so both indices of a double-indexed child
#: role collapse to one shared group: child_subheading_1_2 -> child_subheading,
#: step_title_0 -> step_title, banner_heading -> banner_heading (unchanged).
_INDEX_TAIL_RE = re.compile(r"(?:_\d+)+$")


def _group_of(role: str) -> str:
    return _INDEX_TAIL_RE.sub("", role)


def render_text_tree(base_path: Path, boxes_path: Path, out_path: Path,
                     accent: str | None = None) -> None:
    # main heading = darkened accent of the card's chosen color (shares the
    # banner's hue); falls back to the fixed deep navy when no color is passed.
    head_color = heading_color_for(accent)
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

        use_regular = role in REGULAR_ROLES
        if use_regular:
            prev_file, prev_axes = FONT_FILES["body"], FONT_AXES["body"]
            FONT_FILES["body"], FONT_AXES["body"] = _ARIAL_REGULAR, []

        if role in WIDTH_SIZED_TEXT:
            max_lines, cap = WIDTH_SIZED_TEXT[role]
            size = min(fit_width(txt, "body", x1 - x0, max_lines), cap)
        elif group in TEXT_GROUPS:
            size = text_group_size[group]
        else:
            if use_regular:
                FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes
            continue

        font = make_font("body", size)
        halign = "left" if role in LEFT_ALIGNED else "center"
        # banner_text sits on the dark closing band -> near-white; everything
        # else is dark body copy on the light card body.
        color = BANNER_TEXT_COLOR if role == "banner_text" else BODY_COLOR
        draw_block(draw, txt, font, color, box, halign=halign)
        print(f"  {role:22s} {size:>3}px  {txt[:44]!r}")

        if use_regular:
            FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes

    # --- header groups: uniform size within each group ---
    header_group_size = {}
    for b in header_boxes:
        group = _group_of(b["role"])
        if group not in HEADER_GROUPS:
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
            size = min(fit_width(txt, "header", x1 - x0, 1), TITLE_HEADING_CAP)
            font = make_font("header", size)
            color = head_color
        elif role == "title_kicker":
            size = min(fit_width(txt, "header", x1 - x0, 1), TITLE_KICKER_CAP)
            font = make_font("header", size)
            color = SUBHEAD_COLOR
        elif group in HEADER_GROUPS:
            _max_lines, _cap, color = HEADER_GROUPS[group]
            size = header_group_size[group]
            font = make_font("header", size)
            if color is None:
                # step_title's own index IS the branch; child_subheading is
                # double-indexed and must key off its FIRST index (the
                # parent step), not its own child slot -- see _branch_color.
                color = (color_for_role(role, HEADER_COLOR)
                         if group == "step_title" else _branch_color(role, HEADER_COLOR))
        else:
            continue

        halign = "left" if role in LEFT_ALIGNED else "center"
        draw_block(draw, txt, font, color, box, halign=halign)
        print(f"  {role:22s} {size:>3}px  {txt[:44]!r}")

    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_tree(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
