"""Render text into a filled dashboard-template JSON's boxes, on top of a
finished background+icon+chart composite. Reuses render_text_04_white.py's
low-level helpers (fit_size/fit_width/draw_block/make_font/text_of/px_box),
grouping repeating indexed roles (step_heading/step_text,
chart_title/chart_subtitle, legend_label, stat_number/stat_label,
bottom_label) by role-prefix for uniform per-group sizing -- same pattern as
render_text_comparison.py/render_text_hero.py. `stat_number` uses
spoke_palette's per-index color cycling (matching composite_dashboard.py's
palette-cycled icon coloring for the same role, so a stat column's number
and icon share one hue); `chart_title`/`chart_subtitle` are left-aligned
(the two chart titles read left-aligned in the reference, unlike every
other centered role in this template).

  python schnell/dashboard/render_text_dashboard.py --base card_99_dashboard_composited.png \\
      --boxes card_99_dashboard_boxes_filled.json --out card_99_dashboard_final.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from render_text_04_white import (  # noqa: E402
    BODY_COLOR, FONT_AXES, FONT_FILES, HEADER_COLOR, PAD, SUBHEAD_COLOR,
    draw_block, fit_size, fit_width, make_font, px_box, text_of, wrap,
)
from spoke_palette import color_for_role  # noqa: E402
from accent_color import heading_color_for  # noqa: E402

import ribbon_asset as ra  # noqa: E402

# This template reads entirely in one font -- Arial, bold -- rather than
# render_text_04_white's default PlayfairDisplay-for-headers/OpenSans-for-body
# split. Mutating the shared FONT_FILES/FONT_AXES dicts (rather than adding
# a per-role override) makes every make_font("header"/"body", size) call in
# both this module and the imported fit_size/fit_width resolve to bold
# Arial automatically -- safe because each render is its own `python3
# render_text_dashboard.py` process, so this never leaks into the hub
# template's own process.
# Arial Bold is a static (non-variable) font -- no weight/width axes to
# set, unlike the OpenSans-var.ttf this replaced -- so FONT_AXES is empty
# and make_font's set_variation_by_axes call just no-ops (caught below).
_DEFAULT_BOLD = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Bold.ttf")
_DEFAULT_REGULAR = str(Path(__file__).resolve().parent.parent.parent / "fonts" / "Arial-Regular.ttf")
FONT_FILES["header"] = _DEFAULT_BOLD
FONT_FILES["body"] = _DEFAULT_BOLD
FONT_AXES["header"] = []
FONT_AXES["body"] = []

# title_subtitle reads lighter than the rest of the template (a deliberate
# weight contrast against the bold headings/kickers around it), so it swaps
# in non-bold Arial for its fit_size measurement + draw_block call only --
# FONT_FILES["body"]/FONT_AXES["body"] are swapped to this and back around
# just its handling in _draw_text_boxes. banner_text stays on the default
# bold Arial like every other body-typed role (step_text, chart_subtitle,
# legend_label, stat_label, bottom_label).
REGULAR_ROLES = {"title_subtitle"}

# overrides render_text_04_white's slate-grey BODY_COLOR default with pure
# black for this template only -- shadows the imported name rather than
# mutating render_text_04_white.BODY_COLOR itself, so other templates
# importing that module still get the original slate grey.
BODY_COLOR = (0, 0, 0)

_ACCENT = (10, 132, 137)  # teal (flywheel step 5's own color), same accent
                          # composite_dashboard.py's fixed-accent icons use

# per-group (role-prefix, after stripping trailing _N) size caps and line limits
HEADER_GROUPS = {
    # role_prefix: (max_lines, size_cap, color) -- color=None means palette-cycled via color_for_role
    # None -> per-index color from the ribbon's own six accents, so each step
    # title matches the gradient circle behind it (info.png colors its step
    # titles this way). Resolved with ra.ACCENT_COLORS, NOT spoke_palette's
    # card_02 ramp -- see the color_for_role call in _draw_header_boxes.
    "step_heading": (2, 22, None),
    "chart_title": (2, 24, _ACCENT),  # matches composite_dashboard.py's accent-recolored charts
    "stat_number": (1, 40, None),
}
TEXT_GROUPS = {
    "step_text": (2, 19),
    "chart_subtitle": (2, 18),
    "legend_label": (1, 18),
    "stat_label": (2, 19),
    "bottom_label": (2, 18),
}
# one-off (non-repeating) header roles: bounded by their OWN box (both width
# and height, via fit_size) instead of the unbounded-height fit_width used
# for grouped roles
BOOSTED_HEADER = {
    "card_badge": (44, (255, 255, 255)),  # white, sits on composite_dashboard.py's filled purple badge
    "title_heading": (56, HEADER_COLOR),
    "banner_heading": (38, _ACCENT),
}
# section_kicker is NOT boosted/fit_size'd on its own box -- it instead
# always renders at the exact same size as the chart_title group for this
# card (set in _draw_header_boxes, below), so the two headings read as one
# consistent size across the card regardless of chart_title's per-card
# content-driven size.
# empty now that the template reads in Arial Bold (a static font -- no
# weight axis to push title_heading past the rest of the template's own
# bold weight, unlike the variable OpenSans this replaced). Left in place
# (rather than removed) since _draw_header_boxes still checks it, so a
# future variable-font swap can re-enable a per-role extra-bold boost here.
EXTRA_BOLD_ROLES = {}
# one-off (non-repeating) text roles: bounded by their OWN box
BOOSTED_TEXT = {
    "title_subtitle": 32,
}
# banner_text sized by WIDTH (2 lines), not fit_size against its own box
# height -- that box is only 51px tall, so fit_size (which wraps within both
# box_w AND box_h) shrank a 17-word sentence to 16px to keep 2-3 lines inside
# it. fit_width ignores box height and lets the text grow past the thin box
# (draw_block centres it), same fix as composite_timeline's banner_text.
WIDTH_SIZED_TEXT = {
    "banner_text": (2, 22),
}
# chart_title_0/1, chart_subtitle_1, title_subtitle, and now title_heading/
# section_kicker read left-aligned in the reference (flush with the block/
# column they sit under), unlike the step/stat/badge text which reads
# centered. banner_text is NOT here -- now that it stacks under
# banner_heading (rather than flowing beside it) it's centered in its own
# box, same as banner_heading and matching comparison/timeline's banners.
# stat_number/stat_label are centered (in their own stat-grid column) rather
# than left-aligned.
LEFT_ALIGN_GROUPS = {
    "chart_title", "chart_subtitle", "title_subtitle",
    "title_heading", "section_kicker", "legend_label",
}

# vertical alignment overrides -- everything else defaults to "center".
# banner_heading sits bottom-flush in its (now shorter) box, closer to
# banner_text below it; banner_text is top-flush so ITS wrap grows downward
# off a fixed baseline instead (never pushing up into banner_heading above)
# -- same fixed-gap-on-both-sides pairing as step_heading/step_text below.
# step_heading stays bottom-flush so its wrap grows upward off a fixed
# baseline (never pushing down into step_text below); step_text is top-flush
# so ITS wrap grows downward off a fixed baseline instead (never pushing up
# into step_heading above). stat_number/stat_label are top-flush so each
# row's own icon/number/label share one top baseline instead of drifting to
# different vertical centers as their line counts vary. bottom_label is
# bottom-flush, matching info.png's baseline-on-the-divider-side read for
# that row.
VALIGN_ROLES = {"banner_heading": "bottom", "banner_text": "top", "section_kicker": "bottom"}
VALIGN_GROUPS = {
    "step_heading": "bottom", "step_text": "top",
    "stat_number": "top", "stat_label": "top",
    "bottom_label": "bottom",
}


def _valign_of(role: str, group: str) -> str:
    return VALIGN_ROLES.get(role, VALIGN_GROUPS.get(group, "center"))


_INDEX_RE = re.compile(r"^(.*)_(\d+)$")

# roles composite_dashboard.py paints an opaque fill or pastes an icon
# UNDER: banner_heading/banner_text sit on the pale banner panel *and*
# behind the banner_icon paste (a Stage-2 GPU output), card_badge sits on
# a filled rounded-rect swatch composite_dashboard draws itself. Every
# other role paints onto plain background/chart/icon-adjacent space that
# nothing later in composite_dashboard paints over, so it can be rendered
# any time after Stage 1 (once `boxes` exists) with no compositing
# dependency -- see render_safe_text_overlay/render_text_dashboard_finish.
UNSAFE_ROLES = {"banner_heading", "banner_text", "card_badge"}


def _group_of(role: str) -> str:
    m = _INDEX_RE.match(role)
    return m.group(1) if m else role


def _draw_text_boxes(draw: ImageDraw.ImageDraw, text_boxes: list[dict], W: int, H: int) -> None:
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

    # bottom_label's own longest sentence would otherwise cap this group
    # smaller than legend_label (13-14px vs 17px) even though the two sit in
    # similarly-sized columns -- match legend_label's size per request.
    if "bottom_label" in text_group_size and "legend_label" in text_group_size:
        text_group_size["bottom_label"] = text_group_size["legend_label"]

    for b in text_boxes:
        role = b["role"]
        txt = text_of(b["label"])
        box = px_box(b["box_2d"], W, H)
        x0, y0, x1, y1 = box
        group = _group_of(role)

        use_regular = role in REGULAR_ROLES
        if use_regular:
            prev_file, prev_axes = FONT_FILES["body"], FONT_AXES["body"]
            FONT_FILES["body"], FONT_AXES["body"] = _DEFAULT_REGULAR, []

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
        halign = "left" if group in LEFT_ALIGN_GROUPS else "center"
        draw_block(draw, txt, font, BODY_COLOR, box, halign=halign, valign=_valign_of(role, group))
        print(f"  {role:22s} {size:>3}px  {txt[:44]!r}")

        if use_regular:
            FONT_FILES["body"], FONT_AXES["body"] = prev_file, prev_axes


def _draw_header_boxes(draw: ImageDraw.ImageDraw, header_boxes: list[dict], W: int, H: int,
                       accent: str | None = None) -> None:
    head_color = heading_color_for(accent, HEADER_COLOR)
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

        if role == "section_kicker" and "chart_title" in header_group_size:
            size = header_group_size["chart_title"]
            color = _ACCENT
            font = make_font("header", size)
        elif role in BOOSTED_HEADER:
            cap, color = BOOSTED_HEADER[role]
            if role == "title_heading":
                color = head_color   # darkened accent of the card's chosen color
            elif role == "banner_heading":
                color = head_color   # sits on the color-tinted closing panel
            size = min(fit_size(txt, "header", x1 - x0, y1 - y0), cap)
            font = make_font("header", size)
            if role in EXTRA_BOLD_ROLES:
                try:
                    font.set_variation_by_axes(EXTRA_BOLD_ROLES[role])
                except Exception:
                    pass
        elif group in HEADER_GROUPS:
            _max_lines, _cap, color = HEADER_GROUPS[group]
            size = header_group_size[group]
            font = make_font("header", size)
            if color is None:
                # step titles use the ribbon's own six accents so each matches
                # its gradient circle; stat_number keeps the shared spoke ramp
                pal = ra.ACCENT_COLORS if group == "step_heading" else None
                color = color_for_role(role, SUBHEAD_COLOR, palette=pal)
        else:
            continue

        halign = "left" if group in LEFT_ALIGN_GROUPS else "center"
        draw_box = box
        if role == "card_badge":
            # Bold digits sit metric-high in their line box (ascent padding, no
            # descenders), so a metric-centred "NN" rides ~9% high inside
            # composite's solid badge fill. Nudge the draw box down by that much
            # so the digits read as vertically centred in the badge.
            x0b, y0b, x1b, y1b = box
            nudge = (y1b - y0b) * 0.09
            draw_box = (x0b, y0b + nudge, x1b, y1b + nudge)
        elif role == "banner_heading":
            # Nudge the rendered heading up within its bottom-valigned box
            # (draw-time only -- the geometry box itself, which sets the pale
            # banner panel's height via composite_dashboard's draw_pale_panel,
            # is untouched) to open up a bit more air above banner_text.
            x0b, y0b, x1b, y1b = box
            nudge = (y1b - y0b) * 0.28
            draw_box = (x0b, y0b - nudge, x1b, y1b - nudge)
        valign = _valign_of(role, group)
        if group == "step_heading":
            # step_heading is bottom-flush so a 2-line wrap grows upward off a
            # shared baseline with its 1-line neighbours (see VALIGN_GROUPS
            # comment) -- but that leaves a 1-line heading's own box looking
            # bottom-heavy, with empty air above it that a 2-line heading
            # doesn't have. Center just the ones that actually wrapped to 1
            # line; 2-liners keep the shared-baseline behavior.
            aw = (draw_box[2] - draw_box[0]) - 2 * PAD
            if len(wrap(txt, font, aw)) == 1:
                valign = "center"
        draw_block(draw, txt, font, color, draw_box, halign=halign, valign=valign)
        print(f"  {role:22s} {size:>3}px  {txt[:44]!r}")


def render_text_dashboard(base_path: Path, boxes_path: Path, out_path: Path,
                          accent: str | None = None) -> None:
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    _draw_text_boxes(draw, [b for b in boxes if b["type"] == "text"], W, H)
    _draw_header_boxes(draw, [b for b in boxes if b["type"] == "header"], W, H, accent)
    img.save(out_path)
    print(f"saved {out_path}")


def render_safe_text_overlay(boxes_path: Path, W: int, H: int, out_path: Path,
                             accent: str | None = None) -> Path:
    """Stage-2-safe half: every text/header role EXCEPT UNSAFE_ROLES, drawn
    onto a transparent RGBA layer sized WxH. Needs nothing but `boxes`
    (available right after Stage 1's fill call returns) -- no bg/icon/chart
    pixels -- so it can run concurrently with icon-gen/chart-render."""
    boxes = json.loads(boxes_path.read_text())
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    _draw_text_boxes(draw, [b for b in boxes
                             if b["type"] == "text" and b["role"] not in UNSAFE_ROLES], W, H)
    _draw_header_boxes(draw, [b for b in boxes
                               if b["type"] == "header" and b["role"] not in UNSAFE_ROLES], W, H, accent)
    overlay.save(out_path)
    return out_path


def render_text_dashboard_finish(composited_path: Path, overlay_path: Path,
                                  boxes_path: Path, out_path: Path,
                                  accent: str | None = None) -> None:
    """Stage-3 half: alpha-composite the pre-rendered safe-text overlay onto
    the finished bg+icon+chart+fills composite, then draw the few remaining
    UNSAFE_ROLES (which sit on composite_dashboard's opaque banner-panel/
    card-badge fills, so they must land after compositing) on top."""
    boxes = json.loads(boxes_path.read_text())
    base = Image.open(composited_path).convert("RGBA")
    overlay = Image.open(overlay_path).convert("RGBA")
    img = Image.alpha_composite(base, overlay).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    _draw_text_boxes(draw, [b for b in boxes
                             if b["type"] == "text" and b["role"] in UNSAFE_ROLES], W, H)
    _draw_header_boxes(draw, [b for b in boxes
                               if b["type"] == "header" and b["role"] in UNSAFE_ROLES], W, H, accent)
    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_dashboard(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
