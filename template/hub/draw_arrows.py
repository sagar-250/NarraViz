"""Draw connector arrows from the hub center to each spoke icon.

Runs BEFORE badges/icons are pasted (on the plain background layer), so the
gold badge circles visually cap the line ends -- arrows appear to emerge from
behind the hub badge and terminate under each spoke badge, rather than
floating on top of them.

  python schnell/draw_arrows.py   (renders a standalone test on a blank canvas)
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

import hub_geometry

ARROW_COLOR = (214, 168, 58, 255)   # matches composite_icons_04_er.py's _BADGE_RING gold
ARROW_WIDTH = 3
HEAD_LEN = 14
HEAD_WIDTH = 10


def _box_center_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return ((xmin + xmax) / 2 / 1000 * W, (ymin + ymax) / 2 / 1000 * H)


def draw_arrows(canvas: Image.Image,
                 hub_center_px: tuple[float, float],
                 spoke_targets_px: list[tuple[float, float]],
                 *, color=ARROW_COLOR, width=ARROW_WIDTH,
                 head_len=HEAD_LEN, head_width=HEAD_WIDTH,
                 shorten_start_px: float = 0.0,
                 shorten_end_px: float = 0.0) -> Image.Image:
    """Straight line + filled-triangle arrowhead from hub_center to each
    spoke target, shortened at both ends by shorten_*_px so lines start/end
    at badge edges rather than centers. Returns a new RGBA image."""
    canvas = canvas.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    hx, hy = hub_center_px
    for tx, ty in spoke_targets_px:
        dx, dy = tx - hx, ty - hy
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist

        sx, sy = hx + ux * shorten_start_px, hy + uy * shorten_start_px
        ex, ey = tx - ux * shorten_end_px, ty - uy * shorten_end_px

        draw.line([(sx, sy), (ex, ey)], fill=color, width=width)

        # filled triangle arrowhead at (ex, ey), pointing along (ux, uy)
        perp_x, perp_y = -uy, ux
        base_x, base_y = ex - ux * head_len, ey - uy * head_len
        p1 = (ex, ey)
        p2 = (base_x + perp_x * head_width / 2, base_y + perp_y * head_width / 2)
        p3 = (base_x - perp_x * head_width / 2, base_y - perp_y * head_width / 2)
        draw.polygon([p1, p2, p3], fill=color)

    return Image.alpha_composite(canvas, overlay)


def draw_arrows_for_boxes(canvas: Image.Image, boxes: list[dict],
                           badge_scale: float = 1.55, **kwargs) -> Image.Image:
    """Convenience wrapper: pulls hub_icon + spoke_icon_* centers straight out
    of a hub_geometry-shaped box list, and shortens both ends by half of the
    badge diameter (badge_diameter = min(box_w,box_h) * badge_scale, matching
    composite_icons_04_er.py's own badge sizing) so arrows terminate at badge
    edges."""
    W, H = canvas.size
    by_role = {b["role"]: b for b in boxes}

    def badge_radius(box):
        ymin, xmin, ymax, xmax = box["box_2d"]
        bw = (xmax - xmin) / 1000 * W
        bh = (ymax - ymin) / 1000 * H
        return min(bw, bh) * badge_scale / 2

    hub_box = by_role["hub_icon"]
    hub_center = _box_center_px(hub_box["box_2d"], W, H)
    hub_r = badge_radius(hub_box)

    spoke_roles = sorted(
        (r for r in by_role if r.startswith("spoke_icon_")),
        key=lambda r: int(r.rsplit("_", 1)[1]),
    )
    targets, end_shortens = [], []
    for role in spoke_roles:
        box = by_role[role]
        targets.append(_box_center_px(box["box_2d"], W, H))
        end_shortens.append(badge_radius(box))

    # shorten_end_px varies per-target, so loop per-arrow instead of passing a scalar
    out = canvas.convert("RGBA")
    for target, end_r in zip(targets, end_shortens):
        out = draw_arrows(out, hub_center, [target],
                           shorten_start_px=hub_r, shorten_end_px=end_r, **kwargs)
    return out


if __name__ == "__main__":
    n = 7
    boxes = hub_geometry.generate_hub_layout(n)
    W, H = hub_geometry.DEFAULT_W, hub_geometry.DEFAULT_H
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    out = draw_arrows_for_boxes(canvas, boxes)
    out_path = Path(__file__).parent.parent.parent / "wireframes/hub_geometry_previews/arrow_test.png"
    out.convert("RGB").save(out_path)
    print(f"saved {out_path}")
