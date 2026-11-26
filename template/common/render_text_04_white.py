"""Render text into any filled hub-template JSON's boxes, on top of a
finished background+icon composite. Generalized from a card_04-specific
one-off: base image, boxes JSON, and output path are all parameters now.

Rules (per user):
  * body text (type == "text"): ALL the same font size -> the single largest
    size that still fits every text box (wrapped to box width), so they are
    uniform and none overflow.
  * headers (type == "header": the heading + all subheadings): each auto-fit to
    its OWN box -> grow the font until it hits the box height or the box width,
    whichever binds first.

Text is word-wrapped to the box width and centred (h & v) inside the box.

  python render_text_04_white.py --base card_04_hub_composited.png \\
      --boxes card_04_boxes_filled.json --out card_04_hub_final.png
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from spoke_palette import color_for_role

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Playfair Display (serif) for headings, Open Sans (humanist sans) for body,
# matching the reference card_04.png. Both are variable fonts; we pin a weight.
FONT_FILES = {
    "header": str(_REPO_ROOT / "fonts" / "PlayfairDisplay-var.ttf"),   # Weight axis 400-900
    "body": str(_REPO_ROOT / "fonts" / "OpenSans-var.ttf"),             # axes: Weight 300-800, Width 75-100
}
FONT_AXES = {"header": [700], "body": [400, 100]}


def make_font(role, size):
    f = ImageFont.truetype(FONT_FILES[role], size)
    try:
        f.set_variation_by_axes(FONT_AXES[role])
    except Exception:
        pass
    return f

HEADER_COLOR = (30, 41, 110)     # navy -- main heading only
SUBHEAD_COLOR = (168, 120, 40)   # warm bronze/gold -- subheadings only
# Near-black neutral, replacing a blue-slate (51,65,85). card_02's body copy
# measures a neutral (58,58,60) with no blue cast at all.
BODY_COLOR = (20, 20, 23)        # near-black -- body text
PAD = 4                          # inner padding (px) on each side
LEADING = 1.12                   # line-height multiplier
MIN_SIZE = 6
BODY_MAX_LINES = 2               # body wraps to box width, up to this many lines
                                 # (grows vertically past the thin box, centered)
BODY_MAX = 26                    # hard cap on the uniform body size
SUBHEAD_MAX_LINES = 2            # subheadings wrap up to this many lines within
                                 # box width (box height was grown to fit 2 lines
                                 # at a decent size, see hub_geometry.SUBHEAD_BOX_FRAC)
SUBHEAD_MAX = 30                 # hard cap on the uniform subheading size;
                                 # bigger than body, < main heading
BOOST_SUBHEAD_MAX = 42           # title_subheading + hub_text ("Comfort") are
                                 # NOT part of the shared spoke-subheading pool
                                 # -- they auto-fit their OWN box (bounded by
                                 # both width and height, like the main
                                 # heading) a bit bigger, capped here
CLOSING_TEXT_MAX = 29            # closing_text is NOT part of the shared body
                                 # pool -- it auto-fits its own box (bounded by
                                 # both width and height) a bit bigger, capped
BOTTOM_BAND = 0.82               # boxes whose vertical center (normalized) is
                                 # below this are left-aligned instead of
                                 # centered (applies to both the bottom
                                 # summary heading AND its paired body text,
                                 # so the two lines share a left edge)


def text_of(label):
    return label.split(":", 1)[1].strip()


def px_box(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def line_h(font):
    a, d = font.getmetrics()
    return int(round((a + d) * LEADING))


def wrap(text, font, max_w):
    """Greedy word-wrap to max_w px. Returns list of lines.

    A literal "\\n" in `text` is honored as a forced break (each side still
    greedy-wraps independently) -- lets content-fill force an otherwise
    short, single-line heading onto a second line to match its neighbors'
    wrapped line count, rather than only ever wrapping on width overflow."""
    lines = []
    for para in text.split("\n"):
        words = para.split()
        cur = ""
        for w in words:
            trial = w if not cur else cur + " " + w
            if font.getlength(trial) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def block_size(lines, font):
    bw = max((font.getlength(ln) for ln in lines), default=0)
    return bw, line_h(font) * len(lines)


def fit_size(text, role, box_w, box_h):
    """Largest font size whose wrapped block fits box_w x box_h (minus PAD)."""
    aw, ah = box_w - 2 * PAD, box_h - 2 * PAD
    hi = max(MIN_SIZE, int(ah))
    for size in range(hi, MIN_SIZE - 1, -1):
        font = make_font(role, size)
        lines = wrap(text, font, aw)
        bw, bh = block_size(lines, font)
        if bw <= aw and bh <= ah:
            return size
    return MIN_SIZE


def fit_width(text, role, box_w, max_lines, cap=200):
    """Largest font size that wraps into <= max_lines within box_w. Ignores box
    height (text may grow vertically past the thin box, drawn centred)."""
    aw = box_w - 2 * PAD
    best = MIN_SIZE
    for size in range(MIN_SIZE, cap + 1):
        font = make_font(role, size)
        lines = wrap(text, font, aw)
        bw, _ = block_size(lines, font)
        if len(lines) <= max_lines and bw <= aw:
            best = size
        elif size > best + 2:      # once it stops fitting, no larger size will
            break
    return best


def draw_block(draw, text, font, color, box, halign="center", valign="center",
               line_spacing=1.0):
    """Returns the absolute y-pixel of the actual rendered ink's bottom edge
    (for ANY valign, including "center") -- lets a caller position something
    relative to this block's real content height (which varies with
    wrap-line count) instead of a fixed geometry gap/box edge that only
    holds for the line count a box was calibrated against -- e.g. a
    decorative underline drawn just past a header that may wrap to 1 or 2
    lines depending on its text.

    line_spacing scales the gap BETWEEN wrapped lines within this block only
    (1.0 = default line_h, matching every other call site unchanged); the
    last line's own height always contributes a full line_h so descenders
    on the final line are never clipped."""
    x0, y0, x1, y1 = box
    aw = (x1 - x0) - 2 * PAD
    lines = wrap(text, font, aw)
    if not lines:
        return None
    lh = line_h(font)
    step = lh * line_spacing
    total_h = step * (len(lines) - 1) + lh
    # Font ascent/descent bake in far more "air" above/below the actual
    # glyph ink than PAD alone (e.g. ~30-40px at heading sizes) -- align to
    # the true rendered ink bounds (via textbbox), not nominal line height,
    # so adjacent blocks/decorations actually hug the real content instead
    # of leaving a large metric-driven gap.
    first_bbox = draw.textbbox((0, 0), lines[0], font=font)
    last_bbox = draw.textbbox((0, 0), lines[-1], font=font)
    if valign == "top":
        ty = y0 + PAD - first_bbox[1]
    elif valign == "bottom":
        ty = y1 - PAD - total_h + (lh - last_bbox[3])
    else:
        ty = (y0 + y1) / 2 - total_h / 2
    ink_bottom = ty + step * (len(lines) - 1) + last_bbox[3]
    cx = (x0 + x1) / 2
    for ln in lines:
        lw = font.getlength(ln)
        tx = (x0 + PAD) if halign == "left" else (cx - lw / 2)
        draw.text((tx, ty), ln, font=font, fill=color)
        ty += step
    return ink_bottom


def render_text(base_path: Path, boxes_path: Path, out_path: Path,
                accent: str | None = None) -> None:
    # main heading = darkened accent of the card's chosen color (shares the
    # banner hue); falls back to the fixed deep navy HEADER_COLOR when None.
    from accent_color import heading_color_for
    head_color = heading_color_for(accent, HEADER_COLOR)
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    text_boxes = [b for b in boxes if b["type"] == "text"]
    header_boxes = [b for b in boxes if b["type"] == "header"]

    # closing_text gets its own bigger auto-fit size -- it's not part of the
    # shared uniform-body pool (that pool is for the narrow spoke sentences).
    shared_text_boxes = [b for b in text_boxes if b["role"] != "closing_text"]

    # --- uniform body size: widest size that wraps every text box into
    #     <= BODY_MAX_LINES lines (height overflow allowed), capped at BODY_MAX --
    body_size = BODY_MAX
    if shared_text_boxes:
        per_box = []
        for b in shared_text_boxes:
            x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
            per_box.append(fit_width(text_of(b["label"]), "body", x1 - x0, BODY_MAX_LINES))
        body_size = min(min(per_box), BODY_MAX)
    body_font = make_font("body", body_size)
    print(f"uniform body font size = {body_size}px  ({len(shared_text_boxes)} text boxes)")

    for b in shared_text_boxes:
        if b["role"].startswith("spoke_text_"):
            continue   # drawn in the chained spoke pass below (paired to its heading)
        box = px_box(b["box_2d"], W, H)
        draw_block(draw, text_of(b["label"]), body_font, BODY_COLOR, box, halign="center")

    for b in text_boxes:
        if b["role"] != "closing_text":
            continue
        x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
        size = min(fit_size(text_of(b["label"]), "body", x1 - x0, y1 - y0), CLOSING_TEXT_MAX)
        font = make_font("body", size)
        draw_block(draw, text_of(b["label"]), font, BODY_COLOR, (x0, y0, x1, y1),
                    halign="center", valign="top")
        print(f"  closing_text {size:>3}px")

    # --- headers ---
    #   main heading ("heading:"): auto-fit to its own box (height/width bound).
    #   subheadings: ALL the same uniform size -> the single largest size that
    #     still wraps every subheading box into <= SUBHEAD_MAX_LINES lines
    #     within its own width, capped at SUBHEAD_MAX (mirrors how body text
    #     is sized, so one long subheading doesn't get crushed on its own
    #     while the rest stay large -- box height was grown to accommodate
    #     2-line wrap, see hub_geometry.SUBHEAD_BOX_FRAC).
    #   All centered. title_subheading and hub_text ("Comfort") are NOT part
    #   of the shared spoke-subheading pool -- they get their own bigger
    #   auto-fit size (BOOST_SUBHEAD_MAX), since they're each a one-off
    #   centerpiece/kicker, not one of the repeating spoke labels.
    _boosted_roles = {"title_subheading", "hub_text", "closing_subheading"}
    sub_boxes = [b for b in header_boxes
                 if b["label"].lower().startswith("subheading") and b["role"] not in _boosted_roles]
    subhead_size = SUBHEAD_MAX
    if sub_boxes:
        per_box = []
        for b in sub_boxes:
            x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
            per_box.append(fit_width(text_of(b["label"]), "header", x1 - x0, SUBHEAD_MAX_LINES))
        subhead_size = min(min(per_box), SUBHEAD_MAX)
    subhead_font = make_font("header", subhead_size)
    print(f"uniform subheading font size = {subhead_size}px  ({len(sub_boxes)} subheadings)")

    for b in header_boxes:
        if b["role"].startswith("spoke_subheading_"):
            continue   # drawn in the chained spoke pass below (paired to its text)
        box = px_box(b["box_2d"], W, H)
        x0, y0, x1, y1 = box
        txt = text_of(b["label"])
        is_sub = b["label"].lower().startswith("subheading")
        if b["role"] in _boosted_roles:
            size = min(fit_size(txt, "header", x1 - x0, y1 - y0), BOOST_SUBHEAD_MAX)
            font = make_font("header", size)
            color = color_for_role(b["role"], SUBHEAD_COLOR)
        elif is_sub:
            font, size = subhead_font, subhead_size
            color = color_for_role(b["role"], SUBHEAD_COLOR)
        else:
            size = fit_size(txt, "header", x1 - x0, y1 - y0)
            font = make_font("header", size)
            # main heading takes the card's darkened-accent color (shares the
            # banner hue); HEADER_COLOR when no color was passed.
            color = head_color
        if b["role"] in ("title_subheading", "closing_subheading"):
            valign = "bottom"
        elif b["role"] == "title_heading":
            valign = "top"
        else:
            valign = "center"
        draw_block(draw, txt, font, color, box, halign="center", valign=valign)
        print(f"  header {size:>3}px  {txt[:44]!r}")

    # --- spoke subheading + text: CHAINED per spoke (heading, then text just
    # under the heading's ACTUAL ink), and the whole pair vertically CENTERED on
    # that spoke's icon-row center. Centering (vs top-anchoring at the heading
    # box) is what keeps even gaps when a heading wraps to 2 lines: top-anchoring
    # grew the block DOWNWARD into the spoke below it (the "middle spoke overlaps
    # the one above" on a 3-per-side column); centering grows it symmetrically.
    # Uses the uniform group sizes computed above. ---
    by_role = {b["role"]: b for b in boxes}
    _CHAIN_GAP = int(0.006 * H)
    i = 0
    while f"spoke_subheading_{i}" in by_role:
        sb = by_role[f"spoke_subheading_{i}"]
        sx0, sy0, sx1, sy1 = px_box(sb["box_2d"], W, H)
        scolor = color_for_role(sb["role"], SUBHEAD_COLOR)
        tb = by_role.get(f"spoke_text_{i}")

        # measure the heading (+ text) block so the pair can be centered on the
        # spoke's icon row rather than top-anchored at the heading box.
        sub_lines = wrap(text_of(sb["label"]), subhead_font, (sx1 - sx0) - 2 * PAD)
        _, sub_h = block_size(sub_lines, subhead_font)
        pair_h, tx0, txt_h = sub_h, None, 0
        if tb is not None:
            tx0, ty0, tx1, ty1 = px_box(tb["box_2d"], W, H)
            txt_lines = wrap(text_of(tb["label"]), body_font, (tx1 - tx0) - 2 * PAD)
            _, txt_h = block_size(txt_lines, body_font)
            pair_h += _CHAIN_GAP + txt_h

        icon = by_role.get(f"spoke_icon_{i}")
        if icon is not None:
            ix0, iy0, ix1, iy1 = px_box(icon["box_2d"], W, H)
            row_cy = (iy0 + iy1) / 2
        else:
            row_cy = (sy0 + sy1) / 2
        start_top = row_cy - pair_h / 2

        ink = draw_block(draw, text_of(sb["label"]), subhead_font, scolor,
                         (sx0, start_top, sx1, start_top + sub_h), halign="center", valign="top")
        if tb is not None:
            top = (ink if ink is not None else start_top + sub_h) + _CHAIN_GAP
            draw_block(draw, text_of(tb["label"]), body_font, BODY_COLOR,
                       (tx0, top, tx1, top + txt_h + line_h(body_font)), halign="center", valign="top")
        i += 1



    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
