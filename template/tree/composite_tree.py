"""Composite a filled tree-template JSON onto a chosen background, matching
the card_05.png reference:

  * a gold timeline spine + arrowhead across the top row, with a small ring
    dot marker per milestone;
  * elbow connectors dropping from each milestone down to its own children,
    colored per BRANCH (the step index) via spoke_palette;
  * a colored RING BADGE behind every step/child icon -- a white disk with a
    thin per-branch colored ring and a soft drop shadow (as in the reference's
    green/orange/navy circles) -- with the Schnell icon pasted inside in its
    OWN natural generated colors (the updated natural-color icon rendering
    shared with composite_hub / composite_seq, NOT the archetype's original
    flat single-tone recolor);
  * a numbered corner badge drawn directly from the card id (like
    composite_timeline's card_number chip);
  * a COLORED closing banner band: a gpt-image-2-generated asset
    (assets/banner_<color>.png, from generate_banner_asset.py -- a deep accent
    field with a light-gold wavy ribbon in the bottom-right, matching card_05)
    when one exists for the card's --color, else a flat PIL fallback band; a
    thin gold vertical divider between the emblem (left) and the text; and a
    gold emblem on the left. render_text_tree then draws the gold heading +
    white body text on top of it.

The card's accent color is read from the background filename's "__<color>"
suffix (accent_color.py) -- it selects both the banner asset and the fallback
band's tint.

  python composite_tree.py --boxes card_00_tree_boxes_filled.json \\
      --background ../../backgrounds/.../05_marble_ink_wash__navy.png \\
      --icon-dir ../../icons --card-id 00 --out card_00_tree_composited.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from accent_color import _accent_color_for  # noqa: E402
from icon_fill import fit_icon_to_box  # noqa: E402
from render_text_04_white import make_font  # noqa: E402
from spoke_palette import SPOKE_PALETTE  # noqa: E402

_ICON_COLOR = (30, 41, 110)                # title_badge fill + fallback ring
_LINE_COLOR = (196, 155, 62, 255)          # gold timeline spine + elbow connectors
_GOLD = (214, 178, 95)                     # banner emblem + (in render_text) heading
_BADGE_SCALE = 1.08                        # ring-badge diameter = min(box_w,box_h) * this
                                           # (kept near the AUTHORED box size --
                                           # tree_geometry sized each icon box to
                                           # the reference circle, so a big scale-up
                                           # would collide with the subtitle above
                                           # and the captions below)
_ICON_INSET = 0.68                         # icon longer-edge / badge diameter
_RING_WIDTH = 3
_DISK_FILL = (255, 255, 255, 240)
_MARKER_D = 13
_ARROW_HEAD = 16
_CARD_NUMBER_RADIUS = 10
_BANNER_RADIUS = 28

_STEP_LEADING_RE = re.compile(r"^(step|child)_[a-z]+_(\d+)")
_COLOR_RE = re.compile(r"__(\w+)\.png$")
_ASSETS_DIR = Path(__file__).parent / "assets"


def _color_name(background_path: Path) -> str | None:
    """The accent color WORD from the background filename's "__<color>" suffix
    (accent_color._accent_color_for returns the RGB; here we want the name, to
    select the matching gpt-image-2 banner asset)."""
    m = _COLOR_RE.search(Path(background_path).name)
    return m.group(1) if m else None


def _load_banner_asset(color_name: str | None, w_px: int, h_px: int) -> Image.Image | None:
    """The committed gpt-image-2 banner field for this accent color, resized to
    the banner box and rounded-corner masked. None if no asset exists for the
    color (composite_tree then falls back to a flat PIL band)."""
    if not color_name or w_px <= 0 or h_px <= 0:
        return None
    p = _ASSETS_DIR / f"banner_{color_name}.png"
    if not p.exists():
        return None
    img = Image.open(p).convert("RGBA").resize((w_px, h_px), Image.LANCZOS)
    mask = Image.new("L", (w_px, h_px), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w_px - 1, h_px - 1],
                                            radius=_BANNER_RADIUS, fill=255)
    img.putalpha(mask)
    return img


def _branch_index(role: str) -> int | None:
    """The FIRST index of a step_*/child_* role (the milestone/branch it
    belongs to) -- unlike spoke_palette.color_for_role (which keys off the
    LAST `_N`), a child role like child_icon_1_2 must key off `1`, not `2`,
    so every child colors with its own parent step, not its own sibling slot."""
    m = _STEP_LEADING_RE.match(role)
    return int(m.group(2)) if m else None


def _branch_color(role: str, default: tuple = _ICON_COLOR) -> tuple:
    i = _branch_index(role)
    return SPOKE_PALETTE[i % len(SPOKE_PALETTE)] if i is not None else default


def _band_color(background_path: Path) -> tuple:
    """Deep version of the card's accent (parsed from the "__<color>" filename
    suffix, same plumbing every template uses) -- used only for the flat PIL
    FALLBACK band drawn when no assets/banner_<color>.png exists. Gold + white
    text read cleanly against it. Matches the reference's deep-navy banner."""
    accent = _accent_color_for(background_path)
    return tuple(int(c * 0.62) for c in accent)


def to_natural_icon(icon_path: Path) -> Image.Image:
    """Cut the schnell icon out onto transparency while KEEPING its OWN
    generated colors, rather than flattening it to a single palette tint.
    Background is removed by SAMPLING THE CORNERS (not assuming white) and
    ramping alpha off that color with a soft edge -- identical treatment to
    composite_hub._color_icon / composite_seq.to_natural_icon, so tree icons
    match the other templates' natural-color icons."""
    rgb = np.asarray(Image.open(icon_path).convert("RGB"), dtype=np.int16)
    hh, ww = rgb.shape[:2]
    c = max(4, min(hh, ww) // 12)
    corners = np.concatenate([rgb[:c, :c].reshape(-1, 3), rgb[:c, -c:].reshape(-1, 3),
                              rgb[-c:, :c].reshape(-1, 3), rgb[-c:, -c:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))
    alpha = np.clip((dist - 24) / 40.0, 0.0, 1.0) * 255      # soft ramp off the bg color
    out = np.dstack([rgb, alpha]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def to_tinted_icon(icon_path: Path, color: tuple) -> Image.Image:
    """Schnell icon (dark linework on white) -> a single-COLOR silhouette on
    transparent, boosting mid-tones so a filled icon still reads. Used only
    for the banner emblem, which sits on the dark closing band where a
    natural (dark-on-transparent) icon would vanish -- rendered in gold to
    match the reference's gold Hilton emblem."""
    src = Image.open(icon_path).convert("RGB")
    alpha = ImageOps.invert(ImageOps.grayscale(src))
    alpha = alpha.point(lambda p: min(255, int(p * 2.4)))
    tinted = Image.new("RGBA", src.size, (*color, 0))
    tinted.putalpha(alpha)
    return tinted


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _center_px(box_2d, W, H):
    x0, y0, x1, y1 = _box_px(box_2d, W, H)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _indexed_roles(by_role: dict, prefix: str) -> list[str]:
    return sorted(
        (r for r in by_role if r.startswith(prefix)),
        key=lambda r: int(r.rsplit("_", 1)[1]),
    )


def _steps_and_children(by_role: dict) -> list[tuple[int, list[int]]]:
    """[(step_index, [child_index, ...]), ...] in step order, derived purely
    from which child_icon_<i>_<j> roles are present -- so composite_tree
    never needs the original children_counts list, just the filled boxes."""
    steps: dict[int, list[int]] = {}
    for r in by_role:
        if r.startswith("child_icon_"):
            _, i, j = r.rsplit("_", 2)
            steps.setdefault(int(i), []).append(int(j))
    return sorted((i, sorted(js)) for i, js in steps.items())


def _draw_banner_band(overlay: Image.Image, by_role: dict, w: int, h: int,
                       background_path: Path) -> None:
    """Draw the closing banner band (gpt-image-2 asset or flat fallback) + its
    gold emblem divider onto `overlay`. Shared by composite_tree (default path)
    and bake_banner_band (order-swap path)."""
    if "banner_bg" not in by_role:
        return
    draw = ImageDraw.Draw(overlay)
    band_color = _band_color(background_path)
    bx0, by0, bx1, by1 = _box_px(by_role["banner_bg"]["box_2d"], w, h)
    asset = _load_banner_asset(_color_name(background_path),
                                int(bx1 - bx0), int(by1 - by0))
    if asset is not None:
        overlay.alpha_composite(asset, (int(bx0), int(by0)))
    else:
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=_BANNER_RADIUS,
                                fill=band_color + (255,))
        for k in range(3):     # subtle gold flowing lines, echo the reference wave
            yy = by0 + (by1 - by0) * (0.35 + 0.18 * k)
            draw.arc([bx1 - (bx1 - bx0) * 0.42, yy - 60, bx1 + 40, yy + 120],
                      start=200, end=340, fill=_GOLD + (45,), width=2)
    # thin gold vertical divider between the emblem (left) and the text,
    # positioned from the boxes so it aligns to the emblem edge (card_05
    # has this rule line). Skipped if either role is absent.
    if "banner_icon" in by_role and "banner_heading" in by_role:
        ix0, iy0, ix1, iy1 = _box_px(by_role["banner_icon"]["box_2d"], w, h)
        hx0, _, _, _ = _box_px(by_role["banner_heading"]["box_2d"], w, h)
        dx = (ix1 + hx0) / 2
        dcy = (by0 + by1) / 2
        half = (by1 - by0) * 0.30
        draw.line([(dx, dcy - half), (dx, dcy + half)], fill=_GOLD + (150,), width=2)


def bake_banner_band(boxes: list[dict], background_path: Path, out_path: Path) -> None:
    """Paint ONLY the closing banner band + gold divider onto the background,
    BEFORE render_text_tree draws the banner heading/text on top -- so this
    template can render text CONCURRENTLY with icon-gen (text on the baked bg)
    and then composite the spine/badges/icons on top, instead of the old
    composite->text order. Mirrors composite_hub.bake_closing_panel /
    composite_timeline.bake_banner_band. composite_tree(draw_banner=False) then
    skips re-drawing this band so it never lands over the rendered banner text."""
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _draw_banner_band(overlay, by_role, w, h, background_path)
    Image.alpha_composite(bg, overlay).convert("RGB").save(out_path)


def composite_tree(boxes: list[dict], background_path: Path, icon_dir: Path,
                    card_id: str, out_path: Path, draw_placeholders: bool = True,
                    draw_banner: bool = True) -> None:
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    # --- closing banner band. In the default (composite->render) path it is
    # drawn here, behind everything else; render_text_tree draws the heading +
    # body on top afterwards. In the order-swap path the driver bakes it onto
    # the bg BEFORE text-render and passes draw_banner=False, so we skip it here
    # (re-drawing would paint over the already-rendered banner text). ---
    if draw_banner:
        _draw_banner_band(overlay, by_role, w, h, background_path)

    step_roles = _indexed_roles(by_role, "step_icon_")
    steps_children = _steps_and_children(by_role)

    # --- gold timeline spine + arrowhead + ring dot markers ---
    if step_roles:
        marker_roles = _indexed_roles(by_role, "step_marker_")
        line_y = (_center_px(by_role[marker_roles[0]]["box_2d"], w, h)[1]
                  if marker_roles else _center_px(by_role[step_roles[0]]["box_2d"], w, h)[1])
        step_centers_x = [_center_px(by_role[r]["box_2d"], w, h)[0] for r in step_roles]
        margin = (step_centers_x[-1] - step_centers_x[0]) * 0.08 if len(step_centers_x) > 1 else 40
        lx0, lx1 = step_centers_x[0] - margin, step_centers_x[-1] + margin
        draw.line([(lx0, line_y), (lx1 - _ARROW_HEAD, line_y)], fill=_LINE_COLOR, width=3)
        draw.polygon([(lx1, line_y), (lx1 - _ARROW_HEAD, line_y - _ARROW_HEAD * 0.5),
                      (lx1 - _ARROW_HEAD, line_y + _ARROW_HEAD * 0.5)], fill=_LINE_COLOR)
        for cx in step_centers_x:
            r = _MARKER_D / 2
            draw.ellipse([cx - r, line_y - r, cx + r, line_y + r],
                          fill=(255, 255, 255, 255), outline=_LINE_COLOR, width=3)

    # --- elbow connectors: step -> its own children, colored per branch ---
    for i, child_js in steps_children:
        icon_role, text_role = f"step_icon_{i}", f"step_text_{i}"
        if icon_role not in by_role or text_role not in by_role:
            continue
        color = _branch_color(icon_role) + (255,)
        cx, _ = _center_px(by_role[icon_role]["box_2d"], w, h)
        _, _, _, ty1 = _box_px(by_role[text_role]["box_2d"], w, h)
        child_icon_roles = [f"child_icon_{i}_{j}" for j in child_js if f"child_icon_{i}_{j}" in by_role]
        if not child_icon_roles:
            continue
        child_xs = [_center_px(by_role[r]["box_2d"], w, h)[0] for r in child_icon_roles]
        child_tops = [_box_px(by_role[r]["box_2d"], w, h)[1] for r in child_icon_roles]
        mid_y = ty1 + (min(child_tops) - ty1) * 0.55
        draw.line([(cx, ty1 + 4), (cx, mid_y)], fill=color, width=2)
        draw.line([(min(child_xs), mid_y), (max(child_xs), mid_y)], fill=color, width=2)
        for ccx, ctop in zip(child_xs, child_tops):
            draw.line([(ccx, mid_y), (ccx, ctop - 3)], fill=color, width=2)

    # --- ring badges (white disk + per-branch ring + soft shadow), with the
    # natural-color icon pasted inside each. Drawn on their own layers so the
    # shadow can be blurred and the icons land on top of the disks. ---
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    badge_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    badge_draw = ImageDraw.Draw(badge_layer)
    icon_pastes = []

    def place_badge_icon(role: str, box_2d, ring_color: tuple) -> None:
        icon_path = icon_dir / f"card_{card_id}_{role}.png"
        cx, cy = _center_px(box_2d, w, h)
        x0, y0, x1, y1 = _box_px(box_2d, w, h)
        r = min(x1 - x0, y1 - y0) * _BADGE_SCALE / 2
        shadow_draw.ellipse([cx - r, cy - r + 3, cx + r, cy + r + 3], fill=(0, 0, 0, 55))
        badge_draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                            fill=_DISK_FILL, outline=ring_color + (255,), width=_RING_WIDTH)
        if icon_path.exists():
            icon = fit_icon_to_box(to_natural_icon(icon_path), 2 * r * _ICON_INSET, margin_frac=0.0)
            iw, ih = icon.size
            icon_pastes.append((icon, (int(cx - iw / 2), int(cy - ih / 2))))
        elif draw_placeholders:
            draw.text((cx - r, cy - r - 14), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

    for role in step_roles:
        place_badge_icon(role, by_role[role]["box_2d"], _branch_color(role))
    for i, child_js in steps_children:
        for j in child_js:
            role = f"child_icon_{i}_{j}"
            if role in by_role:
                place_badge_icon(role, by_role[role]["box_2d"], _branch_color(role))

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(4))
    out = Image.alpha_composite(bg, overlay)
    out = Image.alpha_composite(out, shadow_layer)
    out = Image.alpha_composite(out, badge_layer)
    for icon, pos in icon_pastes:
        out.alpha_composite(icon, pos)

    # --- banner emblem: gold silhouette directly on the dark band (no disk) ---
    if "banner_icon" in by_role:
        icon_path = icon_dir / f"card_{card_id}_banner_icon.png"
        bx0, by0, bx1, by1 = _box_px(by_role["banner_icon"]["box_2d"], w, h)
        bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if icon_path.exists():
            emblem = fit_icon_to_box(to_tinted_icon(icon_path, _GOLD),
                                      min(bx1 - bx0, by1 - by0) * 0.95, margin_frac=0.0)
            iw, ih = emblem.size
            out.alpha_composite(emblem, (int(bcx - iw / 2), int(bcy - ih / 2)))
        elif draw_placeholders:
            d = ImageDraw.Draw(out)
            d.text((bx0, by0 - 14), "missing: banner_icon", fill=(220, 180, 90, 230), font=font)

    # --- numbered corner badge: navy rounded square + card id numeral, drawn
    # directly (not LLM content) -- same treatment as composite_timeline's
    # card_number chip. title_badge's type is "marker" precisely so it's
    # skipped by render_text_tree/generate_icons_04_schnell and left for us. ---
    if "title_badge" in by_role:
        d3 = ImageDraw.Draw(out)
        gx0, gy0, gx1, gy1 = _box_px(by_role["title_badge"]["box_2d"], w, h)
        d3.rounded_rectangle([gx0, gy0, gx1, gy1], radius=_CARD_NUMBER_RADIUS, fill=_ICON_COLOR)
        label = card_id.lstrip("0") or "0"
        label = label.zfill(2)
        size = int((gy1 - gy0) * 0.5)
        font_n = make_font("header", size)
        tb = d3.textbbox((0, 0), label, font=font_n)
        d3.text(((gx0 + gx1) / 2 - (tb[2] + tb[0]) / 2, (gy0 + gy1) / 2 - (tb[3] + tb[1]) / 2),
                 label, font=font_n, fill=_GOLD)

    out = out.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    print(f"saved {out_path}  ({len(icon_pastes)}/{n_icons} badge icons found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    boxes = json.loads(args.boxes.read_text())
    composite_tree(boxes, args.background, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
