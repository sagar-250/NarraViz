"""Composite a filled (redesigned) hub-template JSON onto a chosen background.

Layout drawn here (text is added afterwards by render_text_hub.py):
  * a central glowing blue ORB (radial-gradient sphere + soft outer glow +
    faint concentric tech rings) holding the hub icon;
  * DOTTED connector lines from the orb out to each spoke's icon badge, each
    with a small node dot near the orb;
  * per-spoke circular ICON BADGES -- a filled disk in the spoke's palette
    color with the generated icon recolored WHITE on top (matching the
    reference's colored-circle badges), two columns flanking the orb;
  * a bottom KPI STAT ROW of the same colored circular badges (5 of them),
    with thin dividers between cells;
  * a pale rounded CLOSING BANNER panel spanning the card, with the closing
    icon mirrored as symmetric bookends.

Icons are generated standalone (generate_icons_04_schnell.py) on white, cut
out to transparent, recolored to white, and pasted centered on their badge.

  python composite_hub.py --boxes card_04_boxes_filled.json \\
      --background ../backgrounds/gptimage_variants/colors/09_constellation_mesh__navy.png \\
      --icon-dir ../icons --card-id 04 --out card_04_hub_composited.png
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from icon_fill import fit_icon_to_box  # noqa: E402
from panel_fill import bake_pale_panel, draw_pale_panel  # noqa: E402
from accent_color import color_name_for, panel_tint_for  # noqa: E402

import hub_geometry as hg

# --- badges / connectors ---
SPOKE_ICON_FRAC = 1.0            # (spoke icons) natural-color icon size / badge box -- big, no ring
STAT_ICON_FRAC = 1.15           # (stat icons) natural-color icon size / stat-badge box
CONNECTOR_COLOR = (120, 140, 170)  # dotted line + node color (neutral blue-grey)
CONNECTOR_DOT_R = 2.4
CONNECTOR_GAP = 11.0
NODE_R = 5.0
DIVIDER_COLOR = (150, 150, 150, 90)
DECOR_OPACITY = 0.5              # translucent corner illustrations (0..1)


def _organic_vignette(dw: int, dh: int, opacity: float, seed: int) -> Image.Image:
    """Alpha mask (adapted from composite_comparison) that keeps almost the
    whole box opaque but softens the outer border into a gently wavy, non-
    uniform edge, so a corner illustration fades softly into the card instead
    of ending in a hard rectangle. Deterministic per `seed`."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:dh, 0:dw]
    dx = np.minimum(xx, dw - 1 - xx) / (dw * 0.5)
    dy = np.minimum(yy, dh - 1 - yy) / (dh * 0.5)
    d = np.minimum(dx, dy)
    coarse = (rng.random((7, 7)) * 255).astype(np.uint8)
    noise = np.asarray(
        Image.fromarray(coarse).resize((dw, dh), Image.BICUBIC)
        .filter(ImageFilter.GaussianBlur(min(dw, dh) * 0.06))
    ).astype(np.float32) / 255.0
    inset = 0.03 + 0.035 * (noise - 0.5) * 2
    feather = 0.18
    a = np.clip((d - inset) / feather, 0.0, 1.0)
    a = a * a * (3.0 - 2.0 * a)
    alpha = Image.fromarray((a * opacity * 255).astype(np.uint8), "L")
    return alpha.filter(ImageFilter.GaussianBlur(min(dw, dh) * 0.025))

# --- closing banner ---
_BANNER_TINT = (169, 198, 219)   # pale blue, same family as the timeline banner
#: roles + params for the pale closing-banner panel, shared by composite_hub()'s
#: inline draw and bake_closing_panel() so the two never drift.
_CLOSING_PANEL_ROLES = ["closing_icon", "closing_subheading", "closing_text"]
_CLOSING_PANEL_KW = dict(pad_x=30, pad_y=18, radius=26, alpha=255, center_on_card=True)


def bake_closing_panel(boxes: list, background_path: Path, out_path: Path) -> None:
    """Paint the pale closing-banner panel directly onto the background file,
    BEFORE text is rendered on top of it -- for the single-process
    generate_card_full driver, which renders text first and only then
    runs composite_hub() (so a panel drawn inside composite_hub would paint over
    the already-rendered closing text). The staged run_hub_pipeline keeps the
    default composite->render order and lets composite_hub() draw it instead
    (see draw_closing_panel). Mirrors composite_timeline.bake_banner_band."""
    tint = panel_tint_for(color_name_for(background_path), _BANNER_TINT)
    bake_pale_panel(boxes, background_path, out_path,
                    _CLOSING_PANEL_ROLES, tint, **_CLOSING_PANEL_KW)


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _center_px(box_2d, W, H):
    x0, y0, x1, y1 = _box_px(box_2d, W, H)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _indexed_roles(by_role: dict, prefix: str) -> list[str]:
    return sorted((r for r in by_role if r.startswith(prefix)),
                  key=lambda r: int(r.rsplit("_", 1)[1]))


def _color_icon(icon_path: Path, target: float) -> Image.Image | None:
    """Generated icon -> its OWN colors cut out onto transparent, scaled so
    its longer edge is ~`target` px. Used for the big central hub icon and the
    spoke badges, which keep their generated colors (unlike the flat white
    stat-badge silhouettes). The background is removed by SAMPLING THE CORNERS
    (not assuming white): pixels close to the corner color fade to transparent
    with a soft edge ramp, so icons generated on a white, dark, or tinted
    background all cut out cleanly while keeping their real colors."""
    if not icon_path.exists():
        return None
    rgb = np.asarray(Image.open(icon_path).convert("RGB"), dtype=np.int16)
    hh, ww = rgb.shape[:2]
    c = max(4, min(hh, ww) // 12)
    corners = np.concatenate([rgb[:c, :c].reshape(-1, 3), rgb[:c, -c:].reshape(-1, 3),
                              rgb[-c:, :c].reshape(-1, 3), rgb[-c:, -c:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))
    alpha = np.clip((dist - 24) / 40.0, 0.0, 1.0) * 255      # soft ramp off the bg color
    out = np.dstack([rgb, alpha]).astype(np.uint8)
    return fit_icon_to_box(Image.fromarray(out, "RGBA"), target, margin_frac=0.06)


def _white_icon(icon_path: Path, target: float) -> Image.Image | None:
    """Generated icon (dark linework on white) -> a WHITE silhouette on
    transparent, scaled so its longer edge is ~`target` px. Returns None if
    the file is missing."""
    if not icon_path.exists():
        return None
    src = Image.open(icon_path).convert("RGB")
    # dark strokes -> opaque. Boost the alpha so mid-tone FILLED icons (not
    # just thin dark line-art) still read as a solid white silhouette on the
    # colored badge, while true white background stays transparent.
    alpha = ImageOps.invert(ImageOps.grayscale(src))
    alpha = alpha.point(lambda p: min(255, int(p * 2.6)))
    white = Image.new("RGBA", src.size, (255, 255, 255, 0))
    white.putalpha(alpha)
    return fit_icon_to_box(white, target, margin_frac=0.0)


def _dotted_line(draw: ImageDraw.ImageDraw, p0: tuple, p1: tuple,
                 color: tuple, dot_r: float, gap: float) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    n = int(dist // gap)
    for i in range(n + 1):
        px, py = x0 + ux * gap * i, y0 + uy * gap * i
        draw.ellipse([px - dot_r, py - dot_r, px + dot_r, py + dot_r], fill=color)


def composite_hub(boxes: list[dict], background_path: Path, icon_dir: Path,
                  card_id: str, out_path: Path, draw_placeholders: bool = True,
                  draw_closing_panel: bool = True) -> None:
    base = Image.open(background_path).convert("RGBA")
    w, h = base.size
    by_role = {b["role"]: b for b in boxes}

    hub_cx, hub_cy = hg.HUB_CENTER_FRAC[0] * w, hg.HUB_CENTER_FRAC[1] * h
    hub_r = hg.HUB_ICON_RENDER_FRAC_W * w / 2   # big central icon radius

    # --- 0. translucent corner illustrations, BACKMOST (like the comparison
    # template): the generated scene on its own white bg, masked by an organic
    # wide-feather vignette so it fades softly into the card. ---
    for role in ("side_decor_left", "side_decor_right"):
        src = icon_dir / f"card_{card_id}_{role}.png"
        if role not in by_role or not src.exists():
            continue
        dx0, dy0, dx1, dy1 = _box_px(by_role[role]["box_2d"], w, h)
        dw, dh = int(dx1 - dx0), int(dy1 - dy0)
        art = Image.open(src).convert("RGB").resize((dw, dh), Image.LANCZOS).convert("RGBA")
        seed = 11 if role.endswith("left") else 29
        art.putalpha(_organic_vignette(dw, dh, DECOR_OPACITY, seed))
        base.alpha_composite(art, (int(dx0), int(dy0)))

    # --- 1. dotted connectors (from just outside the central icon to each badge) ---
    conn = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(conn)
    for role in _indexed_roles(by_role, "spoke_icon_"):
        bx, by = _center_px(by_role[role]["box_2d"], w, h)
        bx0, by0, bx1, by1 = _box_px(by_role[role]["box_2d"], w, h)
        badge_d = min(bx1 - bx0, by1 - by0)
        dx, dy = bx - hub_cx, by - hub_cy
        dist = math.hypot(dx, dy) or 1.0
        ux, uy = dx / dist, dy / dist
        start = (hub_cx + ux * hub_r * 0.92, hub_cy + uy * hub_r * 0.92)
        end = (bx - ux * badge_d / 2, by - uy * badge_d / 2)
        _dotted_line(cdraw, start, end, CONNECTOR_COLOR + (255,), CONNECTOR_DOT_R, CONNECTOR_GAP)
        # node dot just outside the central icon
        node = (hub_cx + ux * hub_r * 1.12, hub_cy + uy * hub_r * 1.12)
        cdraw.ellipse([node[0] - NODE_R, node[1] - NODE_R, node[0] + NODE_R, node[1] + NODE_R],
                      fill=(255, 255, 255, 255), outline=CONNECTOR_COLOR + (255,), width=2)
    base.alpha_composite(conn)

    # --- 2. big central hub icon (schnell render, in its own colors) ---
    hub_icon = _color_icon(icon_dir / f"card_{card_id}_hub_icon.png", hg.HUB_ICON_RENDER_FRAC_W * w)
    if hub_icon is not None:
        iw, ih = hub_icon.size
        _, iy = _center_px(by_role["hub_icon"]["box_2d"], w, h)
        base.alpha_composite(hub_icon, (int(hub_cx - iw / 2), int(iy - ih / 2)))

    # --- 4. spoke icons: big natural-color icon, no ring/border ---
    for role in _indexed_roles(by_role, "spoke_icon_"):
        cx, cy = _center_px(by_role[role]["box_2d"], w, h)
        x0, y0, x1, y1 = _box_px(by_role[role]["box_2d"], w, h)
        d = min(x1 - x0, y1 - y0)
        icon = _color_icon(icon_dir / f"card_{card_id}_{role}.png", d * SPOKE_ICON_FRAC)
        if icon is not None:
            iw, ih = icon.size
            base.alpha_composite(icon, (int(cx - iw / 2), int(cy - ih / 2)))

    # --- 5. KPI stat icons (big natural-color, no disk) + dividers ---
    stat_icon_roles = _indexed_roles(by_role, "stat_icon_")
    for role in stat_icon_roles:
        cx, cy = _center_px(by_role[role]["box_2d"], w, h)
        x0, y0, x1, y1 = _box_px(by_role[role]["box_2d"], w, h)
        d = min(x1 - x0, y1 - y0)
        icon = _color_icon(icon_dir / f"card_{card_id}_{role}.png", d * STAT_ICON_FRAC)
        if icon is not None:
            iw, ih = icon.size
            base.alpha_composite(icon, (int(cx - iw / 2), int(cy - ih / 2)))
    # thin dividers between stat cells
    if len(stat_icon_roles) > 1:
        div = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ddraw = ImageDraw.Draw(div)
        cells = []
        for r in stat_icon_roles:
            bx0, _, _, _ = _box_px(by_role[r]["box_2d"], w, h)
            lab = f"stat_label_{r.rsplit('_', 1)[1]}"
            lx1 = _box_px(by_role[lab]["box_2d"], w, h)[2] if lab in by_role else bx0
            cells.append((bx0, lx1))
        top = _box_px(by_role[stat_icon_roles[0]]["box_2d"], w, h)[1]
        bot = _box_px(by_role[f"stat_label_{stat_icon_roles[0].rsplit('_', 1)[1]}"]["box_2d"], w, h)[3] \
            if f"stat_label_{stat_icon_roles[0].rsplit('_', 1)[1]}" in by_role else top + 80
        for i in range(len(cells) - 1):
            dx = (cells[i][1] + cells[i + 1][0]) / 2
            ddraw.line([(dx, top), (dx, bot)], fill=DIVIDER_COLOR, width=2)
        base.alpha_composite(div)

    # --- 6. closing banner panel + bookend icons ---
    # draw_closing_panel=False when the driver already baked the panel onto the
    # background before text-render (generate_card_full via
    # bake_closing_panel) -- redrawing it here would cover the closing text.
    if draw_closing_panel:
        tint = panel_tint_for(color_name_for(background_path), _BANNER_TINT)
        banner_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw_pale_panel(banner_overlay, by_role, _CLOSING_PANEL_ROLES,
                        w, h, tint, **_CLOSING_PANEL_KW)
        base.alpha_composite(banner_overlay)
    if "closing_icon" in by_role:
        cx, cy = _center_px(by_role["closing_icon"]["box_2d"], w, h)
        x0, y0, x1, y1 = _box_px(by_role["closing_icon"]["box_2d"], w, h)
        # bookends keep the icon's OWN colors (a flat navy silhouette turns
        # detailed icons like a pin-studded globe into an unreadable blob).
        bico = _color_icon(icon_dir / f"card_{card_id}_closing_icon.png", (y1 - y0) * 0.9)
        if bico is not None:
            iw, ih = bico.size
            base.alpha_composite(bico, (int(cx - iw / 2), int(cy - ih / 2)))
            base.alpha_composite(bico.transpose(Image.FLIP_LEFT_RIGHT),
                                 (int(w - cx - iw / 2), int(cy - ih / 2)))

    out = base.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    n_found = sum(1 for b in boxes if b["type"] == "icon"
                  and (icon_dir / f"card_{card_id}_{b['role']}.png").exists())
    print(f"saved {out_path}  ({n_found}/{n_icons} icons found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="04")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    boxes = json.loads(args.boxes.read_text())
    composite_hub(boxes, args.background, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
