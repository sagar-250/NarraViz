"""Composite a filled hero-template JSON onto a chosen background, matching
card_00.png: a soft radial-gradient bubble behind each spoke (hero_asset.
draw_bubble, tinted with that spoke's accent), the card_00-derived wavy
connector + numbered nodes stamped across the row (hero_asset.paste_connector),
the diffusion-generated icon dropped into each bubble keeping its own colors, a
short accent rule + dot + small doc glyph marking the source line, and a colored
underline under each spoke title.

Replaces the old straight dotted-badge connector: the numbered nodes and the
wave are now baked into the connector asset, so this compositor only paints the
bubbles, the source-line accent, and the per-spoke underlines.

  python schnell/hero/composite_hero.py --boxes card_00_hero_boxes_filled.json \\
      --background ../../backgrounds/.../09_....png --icon-dir ../../icons \\
      --card-id 00 --out card_00_hero_composited.png
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from icon_fill import fit_icon_to_box  # noqa: E402

import hero_asset as ha  # noqa: E402
import hero_geometry as hg  # noqa: E402

_ICON_SCALE = 1.0             # box already sized to the bubble interior
_UNDERLINE_W = 58             # px, per-spoke title underline
_UNDERLINE_GAP = 16           # px below the title box bottom
#: translucent header decor wash (same gamma+opacity treatment as
#: composite_timeline.py's decor)
_DECOR_GAMMA = 0.62
_DECOR_OPACITY = 0.50         # side illustrations at 50% -- present but soft, in
                             # the clear margins away from the centred title text


def to_transparent_icon(icon: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(icon.convert("RGB"))
    alpha = ImageOps.invert(gray)
    alpha = alpha.point(lambda value: 0 if value < 45 else min(255, int(value * 1.35)))
    out = icon.convert("RGBA")
    out.putalpha(alpha)
    return out


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _center_px(box_2d, W, H):
    x0, y0, x1, y1 = _box_px(box_2d, W, H)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _indexed_roles(by_role: dict, prefix: str) -> list[str]:
    return sorted((r for r in by_role if r.startswith(prefix)),
                  key=lambda r: int(r.rsplit("_", 1)[1]))


def composite_hero(boxes: list[dict], background_path: Path, icon_dir: Path,
                    card_id: str, out_path: Path, draw_placeholders: bool = True) -> None:
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}
    sx, sy = w / ha.SRC_W, h / ha.SRC_H

    # --- two translucent side illustrations flanking the centred title, pasted
    # BACKMOST (onto the bg) so text/spokes sit over them. Missing files are
    # silently skipped (matches the timeline decor handling). ---
    def _paste_side_decor(role: str):
        if role not in by_role:
            return
        src = icon_dir / f"card_{card_id}_{role}.png"
        if not src.exists():
            return
        dx0, dy0, dx1, dy1 = _box_px(by_role[role]["box_2d"], w, h)
        dw, dh = int(dx1 - dx0), int(dy1 - dy0)
        art = to_transparent_icon(Image.open(src)).resize((dw, dh), Image.LANCZOS)
        lut = [int(255 * ((i / 255) ** _DECOR_GAMMA) * _DECOR_OPACITY) for i in range(256)]
        art.putalpha(art.getchannel("A").point(lut))
        bg.alpha_composite(art, (int(dx0), int(dy0)))
    _paste_side_decor("side_decor_left")
    _paste_side_decor("side_decor_right")

    # --- colorful flowing ribbon in the bottom corners (hero.png aesthetic) ---
    ha.draw_corner_ribbon(bg)

    # --- two small illustrations flanking the ribbon, pasted OPAQUE (own
    # colors kept, just white keyed to transparent -- like the spoke icons,
    # not the translucent wash the top side_decors use) so they read against
    # the ribbon's dark navy/teal fill on the left, not just a white field. ---
    def _paste_bottom_decor(role: str):
        if role not in by_role:
            return
        src = icon_dir / f"card_{card_id}_{role}.png"
        if not src.exists():
            return
        dx0, dy0, dx1, dy1 = _box_px(by_role[role]["box_2d"], w, h)
        dw, dh = int(dx1 - dx0), int(dy1 - dy0)
        # fit to the SHORTER side -- this box is short and wide (a band, not a
        # square slot), and fitting to the longer side produced a square icon
        # taller than the box, spilling into the spoke text above and off the
        # canvas edge below
        art = fit_icon_to_box(to_transparent_icon(Image.open(src)), min(dw, dh))
        cx, cy = (dx0 + dx1) / 2, (dy0 + dy1) / 2
        nw, nh = art.size
        bg.alpha_composite(art, (int(cx - nw / 2), int(cy - nh / 2)))
    _paste_bottom_decor("bottom_decor_left")
    _paste_bottom_decor("bottom_decor_right")

    # --- soft gradient bubbles behind each spoke icon (drawn first) ---
    icon_roles = _indexed_roles(by_role, "spoke_icon_")
    for role in icon_roles:
        i = int(role.rsplit("_", 1)[1])
        cx, cy = _center_px(by_role[role]["box_2d"], w, h)
        color = ha.SPOKE_COLORS[i % len(ha.SPOKE_COLORS)]
        ha.draw_bubble(bg, cx, cy, ha.CIRCLE_R_PX * sy, color)

    # --- wavy connector + numbered nodes, stamped across the row ---
    ha.paste_connector(bg)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    # (the gold divider is drawn in render_text_hero, chained under the heading;
    #  the per-spoke colored underline is also drawn in render_text_hero, hugging
    #  each title's actual bottom)

    # --- spoke icons dropped into the bubbles (keep their own colors) ---
    icon_pastes = []
    for role in icon_roles:
        icon_path = icon_dir / f"card_{card_id}_{role}.png"
        box = by_role[role]["box_2d"]
        cx, cy = _center_px(box, w, h)
        x0, y0, x1, y1 = _box_px(box, w, h)
        side = max(1, int(max(x1 - x0, y1 - y0) * _ICON_SCALE))
        if icon_path.exists():
            icon = fit_icon_to_box(to_transparent_icon(Image.open(icon_path)), side)
            nw, nh = icon.size
            icon_pastes.append((icon, (int(cx - nw / 2), int(cy - nh / 2))))
        elif draw_placeholders:
            r = side / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 60, 60, 220), width=2)
            draw.text((cx - r, cy - r - 14), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

    # --- unfilled header/text placeholders ---
    for role, b in by_role.items():
        if b["type"] not in ("header", "text") or b["label"]:
            continue
        x0, y0, x1, y1 = _box_px(b["box_2d"], w, h)
        draw.rectangle([x0, y0, x1, y1], outline=(160, 160, 160, 200), width=1)
        draw.text((x0 + 2, y0 + 1), role, fill=(160, 160, 160, 220), font=font)

    out = Image.alpha_composite(bg, overlay)
    for icon, pos in icon_pastes:
        out.alpha_composite(icon, pos)

    out = out.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    print(f"saved {out_path}  ({len(icon_pastes)}/{n_icons} icons found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    boxes = json.loads(args.boxes.read_text())
    composite_hero(boxes, args.background, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
