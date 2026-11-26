"""Composite a filled seq-template JSON onto a chosen background: tinted
node icons (palette-cycled per node via spoke_palette, same treatment as
hero/composite_hero.py's spokes) joined by the boustrophedon connector
arrows (seq_arrows.draw_seq_arrows), plus real full-color photo crops for
the header/footer "photo" boxes -- unlike icons, photos keep their own
colors and are just resized + center-cropped to the box's aspect ratio
("cover" fit), not tinted or alpha-masked.

  python schnell/seq/composite_seq.py --boxes card_00_seq_boxes_filled.json \\
      --background ../../backgrounds/.../09_....png --icon-dir ../../icons \\
      --card-id 00 --out card_00_seq_composited.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from accent_color import _accent_color_for  # noqa: E402
from spoke_palette import color_for_role  # noqa: E402
import icon_fill  # noqa: E402

from seq_arrows import draw_seq_arrows  # noqa: E402

_ICON_COLOR = (30, 41, 110)   # fallback for non-indexed icon roles (none exist today)
# node_icon boxes sit in a tight vertical stack between the badge above and
# the subheading below (same tight-clearance situation as hero's icon row) --
# 1.0 keeps the pasted icon within its own box footprint instead of bleeding
# into neighboring stack elements.
_ICON_SCALE = 1.15
# thin horizontal rule separating the node cycle from the footer block, like
# seq.png's divider. Sits in the gap between the row-2 captions and the footer.
_DIVIDER_Y_FRAC = 0.765
_DIVIDER_COLOR = (206, 190, 160, 255)   # muted warm tan, purely structural


def to_transparent_icon(icon: Image.Image, color=_ICON_COLOR) -> Image.Image:
    """Turn Schnell's white-canvas symbol into one role-colored transparent icon."""
    gray = ImageOps.grayscale(icon.convert("RGB"))
    alpha = ImageOps.invert(gray)
    alpha = alpha.point(lambda value: 0 if value < 45 else min(255, int(value * 1.35)))
    solid = Image.new("RGBA", icon.size, (*color, 0))
    solid.putalpha(alpha)
    return solid


def to_natural_icon(icon_path: Path) -> Image.Image:
    """Cut the schnell icon out onto transparency while KEEPING its OWN
    generated colors (the natural, multi-color look), rather than flattening it
    to a single palette tint. Background is removed by sampling the corner color
    and ramping alpha off it with a soft edge -- identical treatment to
    composite_hub._color_icon, so seq node icons match the other templates'
    natural-color icons."""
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


def cover_crop(photo: Image.Image, box_w: int, box_h: int) -> Image.Image:
    """Resize + center-crop a photo to exactly fill a box_w x box_h rect
    without distortion (the usual CSS "background-size: cover" fit)."""
    src_w, src_h = photo.size
    scale = max(box_w / src_w, box_h / src_h)
    new_w, new_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    resized = photo.convert("RGB").resize((new_w, new_h), Image.LANCZOS)
    x0 = (new_w - box_w) // 2
    y0 = (new_h - box_h) // 2
    return resized.crop((x0, y0, x0 + box_w, y0 + box_h))


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _center_px(box_2d, W, H):
    x0, y0, x1, y1 = _box_px(box_2d, W, H)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def composite_seq(boxes: list[dict], background_path: Path, icon_dir: Path,
                   card_id: str, out_path: Path, draw_placeholders: bool = True) -> None:
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}
    arrow_color = _accent_color_for(background_path) + (255,)

    bg = draw_seq_arrows(bg, boxes, color=arrow_color)

    # divider rule between the node cycle and the footer (matches seq.png)
    dd = ImageDraw.Draw(bg)
    dy = int(_DIVIDER_Y_FRAC * h)
    dd.line([(int(0.03 * w), dy), (int(0.97 * w), dy)], fill=_DIVIDER_COLOR, width=2)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    icon_pastes = []
    photo_pastes = []

    for role, b in by_role.items():
        if b["type"] == "icon":
            icon_path = icon_dir / f"card_{card_id}_{role}.png"
            cx, cy = _center_px(b["box_2d"], w, h)
            x0, y0, x1, y1 = _box_px(b["box_2d"], w, h)
            side = max(1, int(max(x1 - x0, y1 - y0) * _ICON_SCALE))
            if icon_path.exists():
                # autocrop to the visible glyph, then scale THAT to the box (same
                # as icon_fill in the other templates) so the object fills the box
                # instead of being shrunk by the generated canvas's blank margin.
                icon = icon_fill.fit_icon_to_box(to_natural_icon(icon_path), side, margin_frac=0.06)
                iw, ih = icon.size
                icon_pastes.append((icon, (int(cx - iw / 2), int(cy - ih / 2))))
            elif draw_placeholders:
                r = side / 2
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 60, 60, 220), width=2)
                draw.text((cx - r, cy - r - 14), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

        elif b["type"] == "photo":
            photo_path = icon_dir / f"card_{card_id}_{role}.png"
            x0, y0, x1, y1 = _box_px(b["box_2d"], w, h)
            box_w, box_h = max(1, int(x1 - x0)), max(1, int(y1 - y0))
            if photo_path.exists():
                photo = Image.open(photo_path)
                cropped = cover_crop(photo, box_w, box_h)
                photo_pastes.append((cropped, (int(x0), int(y0))))
            elif draw_placeholders:
                draw.rectangle([x0, y0, x1, y1], outline=(200, 60, 60, 220), width=2)
                draw.text((x0 + 2, y0 + 1), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

        elif b["type"] in ("header", "text") and draw_placeholders and not b["label"]:
            x0, y0, x1, y1 = _box_px(b["box_2d"], w, h)
            draw.rectangle([x0, y0, x1, y1], outline=(160, 160, 160, 200), width=1)
            draw.text((x0 + 2, y0 + 1), role, fill=(160, 160, 160, 220), font=font)

    out = Image.alpha_composite(bg, overlay)
    for photo, pos in photo_pastes:
        out.paste(photo, pos)
    for icon, pos in icon_pastes:
        out.alpha_composite(icon, pos)

    out = out.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    n_photos = sum(1 for b in boxes if b["type"] == "photo")
    print(f"saved {out_path}  ({len(icon_pastes)}/{n_icons} icons, {len(photo_pastes)}/{n_photos} photos found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    boxes = json.loads(args.boxes.read_text())
    composite_seq(boxes, args.background, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
