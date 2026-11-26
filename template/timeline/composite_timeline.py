"""Composite a filled timeline-template JSON onto a chosen background: the
card_02-derived gradient ribbon-arrow asset (ribbon_asset.py) for the timeline
row, the diffusion-generated icon for each timeline milestone, each KPI stat
and the closing banner cut out onto a transparent background (grayscale ->
invert -> alpha-mask, keeping each icon's own generated colors), the
matplotlib-rendered chart pasted into its box, and the top-right decor
illustration knocked back to a faint translucent wash.

The timeline row used to be drawn here as a thin gray connector line plus small
colored dot markers, with a colored underline under each step title and each
stat number. All of that is gone: the ribbon artwork supplies the spine, the
circles and the numbering, and card_02 has no underlines.

  python schnell/composite_timeline.py --boxes card_00_timeline_boxes_filled.json \\
      --chart card_00_chart.png --background ../backgrounds/.../09_....png \\
      --icon-dir ../icons --card-id 00 --out card_00_timeline_composited.png
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from icon_fill import fit_icon_to_box  # noqa: E402
from panel_fill import bake_pale_panel  # noqa: E402
from accent_color import color_name_for, panel_tint_for  # noqa: E402
from render_text_04_white import make_font  # noqa: E402

import ribbon_asset as ra  # noqa: E402

_ICON_COLOR = (30, 41, 110)
_BADGE_SCALE = 1.7          # badge diameter = min(box_w,box_h) * this
#: Pale blue for the closing banner panel, chosen so bake_pale_panel's
#: light_tint(tint, 0.72) lands on card_02's own band color, sampled as
#: (231,239,245). _ICON_COLOR's navy tinted the same way comes out a flat
#: lavender-grey instead, which is not what the reference does.
_BANNER_TINT = (169, 198, 219)
#: Opacity multipliers for the decor washes, applied AFTER _DECOR_GAMMA below.
_DECOR_OPACITY = 0.80
#: the banner bookends sit on the tinted banner panel and are downscaled ~2.5x
#: from their generated size, so they need a little more still
_BANNER_DECOR_OPACITY = 0.90
#: card-number chip, sampled from card_02's "02" badge
_CARD_NUMBER_FILL = (11, 63, 110)
_CARD_NUMBER_RADIUS = 8
#: Gamma applied to the decor alpha channel before the opacity multiplier.
#: to_transparent_icon() derives alpha as (255 - grey), which is right for icons
#: -- dark strokes on white -- but the decor illustrations are pale pastel
#: (measured mean grey 247), so their non-white pixels start at only ~52/255.
#: Scaling that linearly can never make them read: even opacity 1.0 tops out
#: near 20% alpha, which is why raising the multiplier twice barely helped.
#: A gamma < 1 lifts those mid-pale pixels toward opaque while leaving true
#: white at alpha 0, so the art stays a wash rather than becoming a hard paste.
_DECOR_GAMMA = 0.5


def to_transparent_icon(icon_path: Path) -> Image.Image:
    """Cut the diffusion-generated icon out onto a transparent background,
    keeping its own generated colors (no flat single-tone re-tint):
    grayscale -> invert (dark strokes become high alpha) -> use as the alpha
    channel of the icon's own RGB."""
    icon = Image.open(icon_path).convert("RGBA")
    gray = ImageOps.grayscale(icon.convert("RGB"))
    alpha = ImageOps.invert(gray)
    icon.putalpha(alpha)
    return icon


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


def bake_banner_band(boxes: list[dict], background_path: Path, out_path: Path) -> None:
    """Paint a pale navy-tint banner panel directly onto the background,
    BEFORE render_text_timeline draws banner_icon/banner_heading/banner_text
    on top of it -- so the panel sits behind the text instead of over it.
    center_on_card + a large pad_x widens it to nearly the card's full width,
    matching the other templates' banner/closing panels."""
    # The two decor bookends now define the panel's horizontal extent (they sit
    # at 70..350 and 1187..1467), so pad_x drops from 110 to 30 -- keeping the old
    # padding on top of them would have pushed the panel to the full card width
    # and flattened its rounded corners. NOTE draw_pale_panel silently draws
    # nothing unless EVERY role listed here exists, so this list must track
    # timeline_geometry's banner roles exactly.
    # panel hue follows the card's chosen color (from the bg's "__<color>"
    # filename suffix), a pale tint of it, instead of a fixed pale blue.
    tint = panel_tint_for(color_name_for(background_path), _BANNER_TINT)
    bake_pale_panel(boxes, background_path, out_path,
                     ["banner_decor_left", "banner_heading", "banner_text",
                      "banner_decor_right"], tint,
                     pad_x=30, pad_y=24, radius=28, center_on_card=True, alpha=255)


def composite_timeline(boxes: list[dict], background_path: Path, chart_path: Path,
                        icon_dir: Path, card_id: str, out_path: Path,
                        draw_placeholders: bool = True) -> None:
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    # NOTE: the banner background band is now baked into the background by
    # bake_banner_band() BEFORE render_text_timeline runs, so banner text is
    # drawn on top of it (fully opaque) instead of the band being drawn over
    # already-rendered text here.

    # --- timeline row: stamp the ribbon artwork straight onto the background ---
    # Goes on first, so the milestone icons pasted further down land on top of
    # the ribbon's white circles rather than under them.
    n_steps = sum(1 for r in by_role if r.startswith("timeline_icon_"))
    ra.paste_ribbon(bg, n_steps)

    icon_pastes = []

    def place_icon(role: str, box_2d, badge_d: float, icon_scale: float):
        icon_path = icon_dir / f"card_{card_id}_{role}.png"
        cx, cy = _center_px(box_2d, w, h)
        side = max(1, int(badge_d * icon_scale))
        if icon_path.exists():
            icon = fit_icon_to_box(to_transparent_icon(icon_path), side)
            new_w, new_h = icon.size
            icon_pastes.append((icon, (int(cx - new_w / 2), int(cy - new_h / 2))))
        elif draw_placeholders:
            r = side / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 60, 60, 220), width=2)
            draw.text((cx - r, cy - r - 14), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

    # --- milestone icons, into the ribbon's whited-out circles ---
    # The box already IS the circle interior (timeline_geometry sizes it from
    # ribbon_asset.ICON_BOX_PX), so no badge scale-up here.
    for role in _indexed_roles(by_role, "timeline_icon_"):
        box = by_role[role]["box_2d"]
        x0, y0, x1, y1 = _box_px(box, w, h)
        place_icon(role, box, min(x1 - x0, y1 - y0), 1.0)

    # --- Schnell-generated KPI icons ---
    for role in _indexed_roles(by_role, "stat_icon_"):
        box = by_role[role]["box_2d"]
        x0, y0, x1, y1 = _box_px(box, w, h)
        badge_d = int(min(x1 - x0, y1 - y0) * _BADGE_SCALE)
        place_icon(role, box, badge_d, 1.0)

    # --- thin translucent vertical dividers between stat items, and between
    #     the last stat and the chart ---
    stat_icon_roles = _indexed_roles(by_role, "stat_icon_")
    stat_label_roles = _indexed_roles(by_role, "stat_label_")
    if stat_icon_roles and stat_label_roles:
        _, top0, _, _ = _box_px(by_role[stat_icon_roles[0]]["box_2d"], w, h)
        _, _, _, bottom0 = _box_px(by_role[stat_label_roles[0]]["box_2d"], w, h)
        centers = [_center_px(by_role[r]["box_2d"], w, h)[0] for r in stat_icon_roles]
        divider_xs = [(centers[i] + centers[i + 1]) / 2 for i in range(len(centers) - 1)]
        if "graph" in by_role and len(centers) >= 2:
            # Close the last cell one HALF-PITCH past the final stat, so all five
            # cells are the same width and each stat sits at its own cell's
            # centre. Putting this divider midway between the last badge and the
            # graph instead (as it used to be) made the fifth cell 224px wide
            # against 184px for the rest, leaving the fifth stat visibly 20px
            # left of centre.
            pitch = centers[-1] - centers[-2]
            gx0, _, _, _ = _box_px(by_role["graph"]["box_2d"], w, h)
            divider_xs.append(min(centers[-1] + pitch / 2, gx0 - 4))
        for dx in divider_xs:
            draw.line([(dx, top0), (dx, bottom0)], fill=(150, 150, 150, 90), width=2)

    out = Image.alpha_composite(bg, overlay)
    for icon, pos in icon_pastes:
        out.alpha_composite(icon, pos)

    # --- chart image ---
    if "graph" in by_role:
        gx0, gy0, gx1, gy1 = _box_px(by_role["graph"]["box_2d"], w, h)
        gw, gh = int(gx1 - gx0), int(gy1 - gy0)
        if chart_path and Path(chart_path).exists():
            chart = Image.open(chart_path).convert("RGBA").resize((gw, gh), Image.LANCZOS)
            out.alpha_composite(chart, (int(gx0), int(gy0)))
        elif draw_placeholders:
            d2 = ImageDraw.Draw(out)
            d2.rectangle([gx0, gy0, gx1, gy1], outline=(200, 60, 60, 220), width=2)
            d2.text((gx0 + 4, gy0 + 3), "missing: graph", fill=(200, 60, 60, 220))

    # --- decor illustrations, as faint translucent washes ---
    # A missing decor file is NOT an error and gets no placeholder:
    # build_superset_mask() in generate_card_full.py calls this function
    # to rough out a placeholder canvas long before any decor has been diffused.
    def paste_decor(role: str, src_name: str, opacity: float,
                     mirror: bool = False, gamma: float = _DECOR_GAMMA) -> None:
        if role not in by_role:
            return
        # prefer a per-role generated image (the standard icon-job naming used
        # by the schnell/handoff pipeline) over the single shared image
        # generate_decor.py's klein9b_full path mirrors onto both sides --
        # a per-role file is already the correct side, so don't flip it too
        src = icon_dir / f"card_{card_id}_{role}.png"
        if src.exists():
            mirror = False
        else:
            src = icon_dir / f"card_{card_id}_{src_name}.png"
            if not src.exists():
                return
        dx0, dy0, dx1, dy1 = _box_px(by_role[role]["box_2d"], w, h)
        dw, dh = int(dx1 - dx0), int(dy1 - dy0)
        # to_transparent_icon keys out the generated white background, then the
        # alpha is scaled down so the art reads as a watermark
        art = to_transparent_icon(src).resize((dw, dh), Image.LANCZOS)
        if mirror:
            art = art.transpose(Image.FLIP_LEFT_RIGHT)
        lut = [min(255, int(255 * ((i / 255) ** gamma) * opacity)) for i in range(256)]
        art.putalpha(art.getchannel("A").point(lut))
        out.alpha_composite(art, (int(dx0), int(dy0)))

    # --- card-number chip, top-left ---
    # Drawn, not generated: the digits are the pipeline's own card id.
    if "card_number" in by_role:
        nx0, ny0, nx1, ny1 = _box_px(by_role["card_number"]["box_2d"], w, h)
        d3 = ImageDraw.Draw(out)
        d3.rounded_rectangle([nx0, ny0, nx1, ny1], radius=_CARD_NUMBER_RADIUS,
                              fill=_CARD_NUMBER_FILL)
        label = card_id.lstrip("0") or "0"
        label = label.zfill(2)
        size = int((ny1 - ny0) * 0.66)
        font_n = make_font("header", size)
        tb = d3.textbbox((0, 0), label, font=font_n)
        d3.text(((nx0 + nx1) / 2 - (tb[2] + tb[0]) / 2,
                  (ny0 + ny1) / 2 - (tb[3] + tb[1]) / 2),
                 label, font=font_n, fill=(255, 255, 255))

    paste_decor("header_decor", "header_decor", _DECOR_OPACITY)
    # Both banner bookends come from ONE generated image; the right-hand copy is
    # mirrored so the pair reads as deliberate symmetry rather than a repeat.
    paste_decor("banner_decor_left", "banner_decor", _BANNER_DECOR_OPACITY)
    paste_decor("banner_decor_right", "banner_decor", _BANNER_DECOR_OPACITY, mirror=True)

    out = out.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    print(f"saved {out_path}  ({len(icon_pastes)}/{n_icons} icons found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--chart", type=Path, default=None)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    boxes = json.loads(args.boxes.read_text())
    composite_timeline(boxes, args.background, args.chart, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
