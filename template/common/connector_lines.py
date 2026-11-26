"""Shared line/marker-drawing primitives for compositors that connect boxes
with dashed ticks, straight connector lines, underlines, or a small diamond
accent. Factored out of composite_timeline.py (which had its own
_dashed_vline/_underline) so other templates -- e.g. composite_hero.py --
reuse the same drawing primitives instead of re-implementing them with a
new template's colors/positions baked in. Every color/position/length is a
caller-supplied parameter; nothing here assumes any one template's palette.
"""
import math


def dashed_line(draw, x0, y0, x1, y1, color, width=2, dash=4, gap=4):
    """Dashed line from (x0,y0) to (x1,y1); works for any orientation
    (horizontal, vertical, or diagonal), unlike a version hardcoded to one
    axis."""
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    d = 0.0
    while d < length:
        d_end = min(d + dash, length)
        draw.line([(x0 + ux * d, y0 + uy * d), (x0 + ux * d_end, y0 + uy * d_end)],
                   fill=color, width=width)
        d += dash + gap


def underline(draw, cx, y, length, color, width=3):
    draw.line([(cx - length / 2, y), (cx + length / 2, y)], fill=color, width=width)


def diamond_marker(draw, cx, cy, r, color):
    draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=color)
