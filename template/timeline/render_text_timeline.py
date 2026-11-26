"""Render text into a filled timeline-template JSON's boxes, on top of a
finished background+icon+chart composite. Reuses render_text_04_white.py's
low-level helpers (wrap/fit_size/fit_width/draw_block/make_font) but needs
different grouping logic: hub had one shared "subheading" pool, but this
template has several independent repeating groups that must each get their
OWN uniform size (timeline dates, timeline event-titles, timeline details,
stat numbers, stat labels), plus one-off boosted elements (title, kicker,
banner) sized to their own box.

  python schnell/render_text_timeline.py --base card_00_timeline_composited.png \\
      --boxes card_00_timeline_boxes_filled.json --out card_00_timeline_final.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from render_text_04_white import (  # noqa: E402
    BODY_COLOR, HEADER_COLOR, MIN_SIZE, PAD, SUBHEAD_COLOR, FONT_AXES, FONT_FILES,
    draw_block, fit_size, fit_width, make_font, px_box, text_of,
)
from spoke_palette import STAT_PALETTE, color_for_role, timeline_step_colors  # noqa: E402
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

# per-group (role-prefix, after stripping trailing _N) size caps and line limits
HEADER_GROUPS = {
    # role_prefix: (max_lines, size_cap, color)
    "title_kicker": (1, 23, SUBHEAD_COLOR),
    # None -> per-index palette color, so each step title matches the ribbon
    # segment behind it (card_02 colors its step titles this way)
    "timeline_title": (2, 22, None),
    # cap eased from 40 -- the big KPI values were reading heavier than the
    # timeline titles above them
    "stat_number": (1, 34, None),            # None -> per-index palette color
    # The closing banner uses the same centered axis as its supporting copy;
    # heading color matches banner_icon's navy (composite_timeline.py's
    # _ICON_COLOR) instead of the gold used elsewhere in this template.
    # 40 rather than card_02's ~47px: at 48 it overpowered the closing line
    # beneath it, which now sits at BODY_CAP (21px) instead of 40px
    "banner_heading": (1, 40, (30, 41, 110)),
}
# Caps eased up toward card_02, whose body copy is noticeably larger than these
# were: its step detail measures 16px of ink (~22px font) and its stat labels
# 17px, against 16/18px FONT sizes here -- i.e. roughly 12-13px of ink.
# One shared body size across the card: the milestone details under the ribbon,
# the stat labels, and the closing banner line all cap at 21px. The details used
# to sit at 16px, visibly smaller than everything else -- not because of this cap
# but because one overlong entry dragged the group down; fill_timeline_content's
# DETAIL_MAX_CHARS now keeps that from happening.
BODY_CAP = 21
TEXT_GROUPS = {
    # 18 rather than BODY_CAP: this row has the least vertical room on the card.
    # Its 2-line block has to fit between the ribbon's circles and the stat
    # badges, and at 21px that block is 68px tall, which collided with the
    # 2-line step titles above it.
    "timeline_detail": (2, 18),
    "stat_label": (2, BODY_CAP),
}
# one-off (non-repeating) text roles: bounded by their OWN box (both width
# and height, via fit_size) instead of the unbounded-height fit_width used
# for grouped roles -- avoids overflowing into a neighboring box
BOOSTED_TEXT = {}
#: role -> (max_lines, size cap) for one-off text sized by WIDTH rather than by
#: fit_size against the box height. title_subtitle moved here because its box is
#: a thin band: fit_size shrank a long subtitle to 14px to keep the wrapped block
#: inside 40px of box, where card_02's subtitle reads at ~20px.
WIDTH_SIZED_TEXT = {
    "title_subtitle": (2, 25),
    # Was (1, 25) pinned to one line -- a long closing sentence had to shrink to
    # ~15px to fit that single line, well under the heading's 40px (see card_02's
    # own banner, and contrast card_25's shorter one-line closer, which read fine
    # at the same cap). Allowing a 2nd line lets fit_width pick a much larger size
    # for long sentences; the banner panel has ~50px of slack below this box
    # before the decor bookends' bottom edge, and draw_block centres text on the
    # box regardless of the box's own (thin) height, so the extra line grows
    # into that slack instead of overflowing the panel.
    "banner_text": (2, 26),
}

#: Roles drawn flush to their box's left edge instead of centred in it. card_02's
#: kicker/heading/subtitle all sit on one left edge at x~125; centring them made
#: short text drift toward the middle of its (deliberately wide) box, so the
#: three lines no longer lined up with each other.
LEFT_ALIGNED = {"title_kicker", "title_heading", "title_subtitle"}

#: Largest title_heading size. 56 puts ~55px of ink on the card, matching
#: card_02's heading (measured ink y 94..148).
TITLE_HEADING_CAP = 56

_INDEX_RE = re.compile(r"^(.*)_(\d+)$")


def _group_of(role: str) -> str:
    m = _INDEX_RE.match(role)
    return m.group(1) if m else role


def render_text_timeline(base_path: Path, boxes_path: Path, out_path: Path,
                         accent: str | None = None) -> None:
    # darkened accent for the main heading AND the closing-banner heading
    # (which sits on the panel tinted to this same color) -- shares one hue.
    head_color = heading_color_for(accent, HEADER_COLOR)
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    text_boxes = [b for b in boxes if b["type"] == "text"]
    header_boxes = [b for b in boxes if b["type"] == "header"]

    # per-step title colors matched to this card's ribbon variant: an n-step
    # ribbon draws its circle rings as an n-position gradient, so the step
    # titles use the parallel n-position gradient over the darker readable
    # anchors (see spoke_palette.timeline_step_colors) -- each title's hue
    # tracks the circle it sits under for any step count, not just n=6.
    n_steps = sum(1 for b in boxes if b["role"].startswith("timeline_icon_"))
    timeline_pal = timeline_step_colors(n_steps) if n_steps else None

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
        elif role in BOOSTED_TEXT:
            size = min(fit_size(txt, "body", x1 - x0, y1 - y0), BOOSTED_TEXT[role])
        elif group in TEXT_GROUPS:
            size = text_group_size[group]
        else:
            if use_regular:
                FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes
            continue

        font = make_font("body", size)
        halign = "left" if role in LEFT_ALIGNED else "center"
        # stat_label sits directly under a stat_number colored by the same
        # index (STAT_PALETTE) -- match it so the pair reads as one colored
        # unit instead of a colored number over plain black caption text.
        color = color_for_role(role, BODY_COLOR, palette=STAT_PALETTE) if group == "stat_label" else BODY_COLOR
        draw_block(draw, txt, font, color, box, halign=halign)
        print(f"  {role:20s} {size:>3}px  {txt[:44]!r}")

        if use_regular:
            FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes

    # --- header groups: uniform size within each group ---
    header_group_size = {}
    for b in header_boxes:
        group = _group_of(b["role"])
        if group not in HEADER_GROUPS or group == "title_kicker" or group == "banner_heading":
            continue  # these two are boosted (own box), not grouped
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
            # Sized by WIDTH on one line, capped -- not by fit_size against the
            # box height, which pinned this at 36px (34px of ink) where card_02
            # has 55px. A heading too long for one line at the cap shrinks until
            # it fits, so this can't overflow into the kicker or subtitle.
            size = min(fit_width(txt, "header", x1 - x0, 1), TITLE_HEADING_CAP)
            font = make_font("header", size)
            color = head_color
        elif group in ("title_kicker", "banner_heading"):
            # Width-sized on one line, like title_heading. Both live in thin
            # bands, so fit_size against the box height throttled them badly:
            # the kicker to ~15px and the closing statement to 31px against
            # card_02's 47px.
            _max_lines, cap, color = HEADER_GROUPS[group]
            if group == "banner_heading":
                color = head_color   # sits on the color-tinted closing panel
            size = min(fit_width(txt, "header", x1 - x0, 1), cap)
            font = make_font("header", size)
        elif group in HEADER_GROUPS:
            _max_lines, _cap, color = HEADER_GROUPS[group]
            size = header_group_size[group]
            font = make_font("header", size)
            if color is None:
                # the 5 stat callouts use their own 5-colour ramp so the row ends
                # on gold like card_02's; the timeline steps use the ribbon
                # variant's own n-position gradient so each title matches its
                # circle regardless of step count
                if group == "stat_number":
                    pal = STAT_PALETTE
                elif group == "timeline_title":
                    pal = timeline_pal
                else:
                    pal = None
                color = color_for_role(role, HEADER_COLOR, palette=pal)
        else:
            continue

        halign = "left" if role in LEFT_ALIGNED else "center"
        draw_block(draw, txt, font, color, box, halign=halign)
        print(f"  {role:20s} {size:>3}px  {txt[:44]!r}")

    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_timeline(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
