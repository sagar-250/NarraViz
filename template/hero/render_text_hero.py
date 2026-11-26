"""Render text into a filled hero-template JSON's boxes, on top of a finished
background+bubble+connector+icon composite, matching card_00.png:

  * a LEFT-aligned title block -- a big serif heading whose key-stat is drawn in
    a bright accent blue (the rest navy), a two-line navy subtitle, and a small
    source line;
  * five centred navy spoke titles (the colored underline is drawn by
    composite_hero), each over a short centred stat line whose key-stat is drawn
    in that spoke's own accent color.

Key-stats are marked in the content with [[double brackets]] (see
fill_hero_content); everything inside is drawn in the accent color, the rest in
the base color, with proper word-wrapping across the coloured runs.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from render_text_04_white import (  # noqa: E402
    BODY_COLOR, HEADER_COLOR, PAD, make_font, line_h, px_box, text_of,
)

import hero_asset as ha  # noqa: E402
import hero_geometry as hg  # noqa: E402
from accent_color import heading_color_for, accent_for  # noqa: E402

_KEYSTAT_BLUE = (37, 86, 232)     # card_00's headline "$16.76B" blue
_EYEBROW = (17, 94, 128)          # teal-blue eyebrow subtitle (hero.png)
_INTRO_GRAY = (96, 100, 116)      # gray intro line (hero.png)
_GOLD = ha.RIBBON_GOLD            # divider rule + diamond
# Tolerant of the malformed brackets the LLM sometimes emits around a key stat
# -- [[[[70]]]] (multiplied), [$16.76B ]] / [[70] (unbalanced), [70] (single) --
# not just a clean [[x]]. Matches ONE-OR-MORE brackets on each side and takes
# the inner text as the accented span; _debracket() then scrubs any residual
# stray bracket so a literal "[" or "]" can never survive onto the canvas.
_MARK = re.compile(r"\[+\s*(.+?)\s*\]+")

# per-group size caps (uniform within each group, sized from the widest member)
SPOKE_TITLE_CAP = 30
SPOKE_TEXT_CAP = 22
TITLE_HEADING_CAP = 96
SUBTITLE_CAP = 44
SOURCE_CAP = 24


def _debracket(word: str) -> str:
    """Remove any residual stray bracket chars (from unbalanced/odd LLM markup
    the _MARK pass didn't consume) so none ever render literally."""
    return word.replace("[", "").replace("]", "")


def _strip(text: str) -> str:
    return _debracket(_MARK.sub(r"\1", text))


def _runs(text: str):
    """[(word, is_accent)] tokens, splitting [[..]] spans into accented words.
    Every token is de-bracketed and empty tokens dropped, so a literal bracket
    can never reach the canvas even when the LLM emits malformed markup."""
    out, i = [], 0
    for m in _MARK.finditer(text):
        for wd in text[i:m.start()].split():
            out.append((wd, False))
        for wd in m.group(1).split():
            out.append((wd, True))
        i = m.end()
    for wd in text[i:].split():
        out.append((wd, False))
    return [(_debracket(wd), acc) for wd, acc in out if _debracket(wd)]


def _wrap_runs(runs, font, max_w):
    """Greedy wrap a run list into lines (each a list of (word, accent))."""
    space = font.getlength(" ")
    lines, cur, cur_w = [], [], 0.0
    for wd, acc in runs:
        ww = font.getlength(wd)
        add = ww if not cur else ww + space
        if cur and cur_w + add > max_w:
            lines.append(cur)
            cur, cur_w = [(wd, acc)], ww
        else:
            cur.append((wd, acc))
            cur_w += add
    if cur:
        lines.append(cur)
    return lines


def _fit_rich(text, role, box_w, box_h, cap):
    """Largest size whose stripped text wraps inside box_w x box_h."""
    aw, ah = box_w - 2 * PAD, box_h - 2 * PAD
    runs = _runs(text)
    for size in range(min(cap, int(ah) if ah > cap else cap), 5, -1):
        font = make_font(role, size)
        lines = _wrap_runs(runs, font, aw)
        bw = max((sum(font.getlength(w) + font.getlength(" ") for w, _ in ln) for ln in lines), default=0)
        if bw <= aw + font.getlength(" ") and line_h(font) * len(lines) <= ah:
            return size, font, lines
    font = make_font(role, 6)
    return 6, font, _wrap_runs(runs, font, aw)


def _draw_rich(draw, lines, font, base, accent, box, halign, valign="top"):
    x0, y0, x1, y1 = box
    space = font.getlength(" ")
    lh = line_h(font)
    total_h = lh * len(lines)
    if valign == "center":
        y = y0 + ((y1 - y0) - total_h) / 2
    elif valign == "bottom":
        y = y1 - total_h
    else:
        y = y0
    for ln in lines:
        lw = sum(font.getlength(w) for w, _ in ln) + space * (len(ln) - 1)
        if halign == "center":
            x = x0 + ((x1 - x0) - lw) / 2
        elif halign == "right":
            x = x1 - lw
        else:
            x = x0
        for wd, acc in ln:
            draw.text((x, y), wd, font=font, fill=accent if acc else base)
            x += font.getlength(wd) + space
        y += lh
    return y


def _group_size_rich(boxes, role_prefix, role_type, cap, max_lines, W, H):
    """One uniform size for a spoke group, from its narrowest member."""
    sizes = []
    for b in boxes:
        if not b["role"].startswith(role_prefix):
            continue
        x0, y0, x1, y1 = px_box(b["box_2d"], W, H)
        runs = _runs(text_of(b["label"]))
        for size in range(cap, 5, -1):
            font = make_font(role_type, size)
            lines = _wrap_runs(runs, font, (x1 - x0) - 2 * PAD)
            bw = max((sum(font.getlength(w) + font.getlength(" ") for w, _ in ln) for ln in lines), default=0)
            if len(lines) <= max_lines and bw <= (x1 - x0) - 2 * PAD + font.getlength(" "):
                sizes.append(size)
                break
    return min(sizes) if sizes else 6


def render_text_hero(base_path: Path, boxes_path: Path, out_path: Path,
                     accent: str | None = None) -> None:
    boxes = json.loads(boxes_path.read_text())
    img = Image.open(base_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    by_role = {b["role"]: b for b in boxes}
    # main title takes the card's darkened-accent color, its keystat span the mid
    # accent -- so the cover heading shares the chosen color system. Falls back to
    # the fixed navy/blue when no color was passed.
    head_color = heading_color_for(accent, HEADER_COLOR)
    keystat_color = accent_for(accent) if accent else _KEYSTAT_BLUE

    # --- title block (CENTERED, hero.png structure), CHAINED so the divider,
    # eyebrow and intro sit tightly below the heading's actual ink regardless of
    # whether the heading is 1 or 2 lines ---
    cxc = W / 2
    # heading (keystat blue), drawn top-valigned in its box
    b = by_role["title_heading"]
    box = px_box(b["box_2d"], W, H)
    size, font, lines = _fit_rich(text_of(b["label"]), "header", box[2] - box[0], box[3] - box[1], TITLE_HEADING_CAP)
    # colored title (darkened accent), with the keystat run in the mid accent
    yb = _draw_rich(draw, lines, font, head_color, keystat_color, box, "center", "top")

    # gold divider rule + centre diamond, just under the heading ink
    dy = yb + 22
    half, ds = hg.DIVIDER_HALF_W * W, 8
    draw.line([(cxc - half, dy), (cxc - ds - 3, dy)], fill=_GOLD, width=2)
    draw.line([(cxc + ds + 3, dy), (cxc + half, dy)], fill=_GOLD, width=2)
    draw.polygon([(cxc, dy - ds), (cxc + ds, dy), (cxc, dy + ds), (cxc - ds, dy)], fill=_GOLD)

    # eyebrow subtitle (teal), then gray intro -- each chained below the previous
    b = by_role["title_subtitle"]
    bx = px_box(b["box_2d"], W, H)
    size, font, lines = _fit_rich(text_of(b["label"]), "body", bx[2] - bx[0], bx[3] - bx[1], SUBTITLE_CAP)
    yb = _draw_rich(draw, lines, font, _EYEBROW, _EYEBROW, (bx[0], dy + 20, bx[2], H), "center", "top")
    sub_nlines = len(lines)

    b = by_role["title_text"]
    bx = px_box(b["box_2d"], W, H)
    size, font, lines = _fit_rich(text_of(b["label"]), "body", bx[2] - bx[0], bx[3] - bx[1], SOURCE_CAP)
    # The intro is chained 12px under the subtitle's ink. A 2-LINE subtitle
    # pushes that anchor down far enough that the intro collides with the
    # spoke-icon row below it; a 1-line subtitle leaves it clear. So ONLY when
    # the subtitle wrapped to 2+ lines, clamp the intro's top up so its block
    # still clears the spoke icons (pulling it into the open space just below
    # the subtitle). The 1-line case is untouched.
    intro_top = yb + 12
    if sub_nlines >= 2:
        asc, desc = font.getmetrics()
        intro_h = max(1, len(lines)) * int((asc + desc) * 1.12)
        spoke_top = min((px_box(sb["box_2d"], W, H)[1] for sb in boxes
                         if sb["role"].startswith("spoke_icon_")), default=H)
        intro_top = min(intro_top, spoke_top - intro_h - 12)
    # near-black (not grey) intro line, per user preference
    _draw_rich(draw, lines, font, BODY_COLOR, BODY_COLOR, (bx[0], intro_top, bx[2], H), "center", "top")
    print(f"  title block chained (divider y={dy:.0f}, subtitle {sub_nlines} line(s), intro_top={intro_top:.0f})")

    # --- each spoke's title + underline + stat text CHAINED together from one
    # shared TOP anchor (just below the connector). So a 1-line-title spoke's
    # whole block sits high and compact, and a 2-line-title spoke's block simply
    # extends lower -- the block "shifts up together" when the title is short,
    # with the underline always hugging the title and the text right beneath. ---
    tsize = _group_size_rich(boxes, "spoke_subheading_", "header", SPOKE_TITLE_CAP, 2, W, H)
    tfont = make_font("header", tsize)
    xsize = _group_size_rich(boxes, "spoke_text_", "body", SPOKE_TEXT_CAP, 3, W, H)
    xfont = make_font("body", xsize)
    uw = 58 * (W / 1536)
    title_top = 0.716 * H
    for b in boxes:
        if not b["role"].startswith("spoke_subheading_"):
            continue
        i = int(b["role"].rsplit("_", 1)[1])
        accent = ha.SPOKE_COLORS[i % len(ha.SPOKE_COLORS)]
        tb = px_box(b["box_2d"], W, H)
        cx = (tb[0] + tb[2]) / 2
        # title, top-anchored at the shared y -- colored to match this spoke's
        # own connector-node number (the underline and stat keystat below it
        # already do; the title text itself was left at a flat HEADER_COLOR)
        tlines = _wrap_runs(_runs(text_of(b["label"])), tfont, (tb[2] - tb[0]) - 2 * PAD)
        yb = _draw_rich(draw, tlines, tfont, accent, accent,
                        (tb[0], title_top, tb[2], H), "center", "top")
        # colored underline hugging the title's bottom
        uy = yb + 11
        draw.line([(cx - uw / 2, uy), (cx + uw / 2, uy)], fill=accent, width=4)
        # stat text chained just below the underline
        xb = px_box(by_role[f"spoke_text_{i}"]["box_2d"], W, H)
        xlines = _wrap_runs(_runs(text_of(by_role[f"spoke_text_{i}"]["label"])),
                            xfont, (xb[2] - xb[0]) - 2 * PAD)
        _draw_rich(draw, xlines, xfont, BODY_COLOR, accent, (xb[0], uy + 15, xb[2], H), "center", "top")
    print(f"  spoke titles {tsize}px  spoke text {xsize}px")

    img.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_text_hero(args.base, args.boxes, args.out)


if __name__ == "__main__":
    main()
