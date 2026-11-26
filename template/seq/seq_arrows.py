"""Boustrophedon connector arrows: straight arrows between consecutive nodes
within a row, plus two curved edges that need to dodge a text column instead
of a straight line: the row-wrap (last node of row 1 -> first node of row 2,
same x-column, bowed right) and the final "loop-back" arrow from the last
node back to the first (also same x-column -- both leftmost -- bowed left).
Both curved edges reuse the same quadratic-bezier + triangle-arrowhead
primitive; every other edge reuses hub/draw_arrows.py's straight-line
primitive directly.

  python schnell/seq/seq_arrows.py   (renders a standalone test on a blank canvas)
"""
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "hub"))
from draw_arrows import draw_arrows as _draw_straight_arrow  # noqa: E402

import seq_geometry as sg

ARROW_COLOR = (214, 168, 58, 255)
ARROW_WIDTH = 3
HEAD_LEN = 14
HEAD_WIDTH = 10


def _box_center_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return ((xmin + xmax) / 2 / 1000 * W, (ymin + ymax) / 2 / 1000 * H)


def _bezier_points(p0, ctrl, p1, steps=40):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * ctrl[0] + t ** 2 * p1[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * ctrl[1] + t ** 2 * p1[1]
        pts.append((x, y))
    return pts


def _trim(points, from_start, radius):
    if radius <= 0:
        return points
    origin = points[0] if from_start else points[-1]
    ordered = points if from_start else list(reversed(points))
    kept = [p for p in ordered if math.hypot(p[0] - origin[0], p[1] - origin[1]) >= radius]
    return kept if from_start else list(reversed(kept))


def draw_curved_arrow(canvas: Image.Image, start: tuple[float, float], end: tuple[float, float],
                       *, bow_px: float, color=ARROW_COLOR, width=ARROW_WIDTH,
                       head_len=HEAD_LEN, head_width=HEAD_WIDTH,
                       shorten_start_px: float = 0.0, shorten_end_px: float = 0.0) -> Image.Image:
    """Quadratic-bezier curve + filled-triangle arrowhead from start to end,
    bowed sideways by bow_px (positive bows toward -x/left, negative toward
    +x/right). Returns a new RGBA image."""
    canvas = canvas.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    ctrl = (mx - bow_px, my)
    pts = _bezier_points(start, ctrl, end, steps=160)
    pts = _trim(pts, True, shorten_start_px)
    pts = _trim(pts, False, shorten_end_px)
    if len(pts) < 2:
        return canvas

    draw.line(pts, fill=color, width=width, joint="curve")

    p_end, p_prev = pts[-1], pts[-2]
    dx, dy = p_end[0] - p_prev[0], p_end[1] - p_prev[1]
    dist = math.hypot(dx, dy)
    if dist > 1e-6:
        ux, uy = dx / dist, dy / dist
        perp_x, perp_y = -uy, ux
        base_x, base_y = p_end[0] - ux * head_len, p_end[1] - uy * head_len
        p1 = p_end
        p2 = (base_x + perp_x * head_width / 2, base_y + perp_y * head_width / 2)
        p3 = (base_x - perp_x * head_width / 2, base_y - perp_y * head_width / 2)
        draw.polygon([p1, p2, p3], fill=color)

    return Image.alpha_composite(canvas, overlay)


def draw_seq_arrows(canvas: Image.Image, boxes: list[dict], *, badge_scale: float = 1.5,
                     loop_bow_px: float = 240.0, wrap_bow_px: float = 440.0,
                     close_loop: bool = False, **kwargs) -> Image.Image:
    """Draws every node-to-node connector. Most consecutive-node edges are
    horizontal (same row) and a plain straight arrow between icon centers never
    crosses any text. The one row-wrap edge (last node of row 1 -> first node of
    row 2) is vertical instead -- both nodes share the same x-column, so a
    straight line between their icon centers would run directly through the
    intervening subheading/badge text sitting in that column. Detected here by
    comparing dx/dy and bowed out to +x (right, away from the rest of the
    diagram) by wrap_bow_px instead of drawn straight.

    close_loop (default False): when True, also draw the curved loop-back edge
    from the last node back to the first (bowed -x/left by loop_bow_px). It is
    OFF by default because that left arc, spanning the full diagram height,
    unavoidably grazes the leftmost node's caption (which sits centered directly
    beneath its icon); the sequence reads fine as an open S-flow without it.

    Arrow ends are shortened to each node icon's own badge radius, matching
    hub/draw_arrows.py's draw_arrows_for_boxes convention."""
    W, H = canvas.size
    by_role = {b["role"]: b for b in boxes}
    n = 0
    while f"node_icon_{n}" in by_role:
        n += 1

    # Render the whole arrow layer SUPERSAMPLED (ss x) on a transparent canvas,
    # then downscale with LANCZOS -- PIL's draw.line/polygon have no
    # anti-aliasing, so drawing at 1x gives jagged, unevenly-thick curves; 4x +
    # downscale yields smooth, uniform-width vector-quality arrows. All geometry
    # is resolution-independent (box_2d is permille), so it scales for free.
    ss = 4
    Ws, Hs = W * ss, H * ss

    def radius(i):
        ymin, xmin, ymax, xmax = by_role[f"node_icon_{i}"]["box_2d"]
        bw = (xmax - xmin) / 1000 * Ws
        bh = (ymax - ymin) / 1000 * Hs
        return min(bw, bh) * badge_scale / 2

    centers = [_box_center_px(by_role[f"node_icon_{i}"]["box_2d"], Ws, Hs) for i in range(n)]
    radii = [radius(i) for i in range(n)]
    style = dict(width=ARROW_WIDTH * ss, head_len=HEAD_LEN * ss,
                 head_width=HEAD_WIDTH * ss, **kwargs)

    layer = Image.new("RGBA", (Ws, Hs), (0, 0, 0, 0))
    for i in range(n - 1):
        start, end = centers[i], centers[i + 1]
        dx, dy = end[0] - start[0], end[1] - start[1]
        if abs(dy) > abs(dx):
            layer = draw_curved_arrow(layer, start, end, bow_px=-wrap_bow_px * ss,
                                       shorten_start_px=radii[i], shorten_end_px=radii[i + 1], **style)
        else:
            layer = _draw_straight_arrow(layer, start, [end],
                                          shorten_start_px=radii[i], shorten_end_px=radii[i + 1], **style)
    if close_loop:
        layer = draw_curved_arrow(layer, centers[-1], centers[0], bow_px=loop_bow_px * ss,
                                   shorten_start_px=radii[-1], shorten_end_px=radii[0], **style)

    layer = layer.resize((W, H), Image.LANCZOS)
    return Image.alpha_composite(canvas.convert("RGBA"), layer)


if __name__ == "__main__":
    boxes = sg.generate_seq_layout(8)
    W, H = sg.DEFAULT_W, sg.DEFAULT_H
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    out = draw_seq_arrows(canvas, boxes)
    out_path = Path(__file__).parent.parent.parent / "wireframes/seq_geometry_previews/arrow_test.png"
    out.convert("RGB").save(out_path)
    print(f"saved {out_path}")
