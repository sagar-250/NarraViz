"""Shared geometry/colour constants for the card_00-derived hero spoke row,
the paste helper for its cropped wavy connector asset, and the procedural
soft-gradient "bubble" each spoke icon sits inside.

The hero card ALWAYS has exactly 5 spokes, so the five circle x-centres are
fixed (measured off card_00.png) and the connector art (wave + 01..05 nodes) is
a fixed crop with those five nodes baked into its pixels -- same asset-locked
approach as template/dashboard's ribbon. The soft colour bubbles behind the
icons are NOT cropped (their own icons can't be cleanly removed from the
gradient); they're drawn procedurally per spoke instead, tinted with that
spoke's accent from SPOKE_COLORS.

All values measured off card_00.png (1536x1024).
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SRC_W, SRC_H = 1536, 1024

#: card_00's page background (light cool wash); the connector alpha key is
#: measured against this
PAGE_BG = (250, 249, 252)

N_SPOKES = 5                                     # fixed -- the card is always 5

#: circle (bubble) x-centres, measured off card_00.png. NOT a formula -- the
#: connector nodes are baked at these x's.
CIRCLE_CX_PX = [198, 482, 767, 1050, 1334]
CIRCLE_CY_PX = 575                               # bubble centre y
CIRCLE_R_PX = 90                                 # bubble outer radius

#: cropped wavy-connector band (wave + the five numbered nodes), below the
#: bubbles. Node centres sit at CIRCLE_CX_PX, mid-band.
CONN_Y0, CONN_Y1 = 672, 728
NODE_CY = 694

#: per-spoke accent colours, sampled from card_00's node numerals
#: (blue -> teal -> purple -> red -> teal), lightly saturated for text/rings.
SPOKE_COLORS = [
    (24, 72, 196),     # 1 blue
    (6, 110, 122),     # 2 teal
    (92, 20, 196),     # 3 purple
    (206, 24, 30),     # 4 red
    (12, 118, 132),    # 5 teal
]

#: side of the square box a generated icon is fitted into, inside a bubble.
#: card_00's own bubble icons run ~120px across; icon_fill insets by its margin,
#: so 168 * 0.75 = 126px rendered sits inside the bubble.
ICON_BOX_PX = 168
ICON_MARGIN_FRAC = 0.25

CONNECTOR_PATH = Path(__file__).parent / "assets" / "hero_connector.png"


def load_connector() -> Image.Image:
    if not CONNECTOR_PATH.exists():
        raise FileNotFoundError(
            f"{CONNECTOR_PATH} missing -- run: python3 extract_connector_asset.py")
    return Image.open(CONNECTOR_PATH).convert("RGBA")


def paste_connector(canvas: Image.Image) -> Image.Image:
    """alpha_composite the wavy connector+nodes onto an RGBA canvas at its
    measured y offset, rescaling if the canvas isn't the reference size."""
    conn = load_connector()
    w, h = canvas.size
    y = CONN_Y0
    if (w, h) != (SRC_W, SRC_H):
        sx, sy = w / SRC_W, h / SRC_H
        conn = conn.resize((max(1, round(conn.width * sx)),
                             max(1, round(conn.height * sy))), Image.LANCZOS)
        y = round(CONN_Y0 * sy)
    canvas.alpha_composite(conn, (0, y))
    return canvas


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def draw_bubble(canvas: Image.Image, cx: float, cy: float, r: float,
                color: tuple, samples: int = 48) -> None:
    """Draw card_00's soft spoke bubble: a radial gradient from a pale tint of
    `color` at the centre out to fully transparent at the rim, with a thin
    slightly-stronger ring at the edge. Drawn straight onto the RGBA `canvas`
    (under the icon, which is pasted separately on top)."""
    r = int(round(r))
    size = r * 2 + 4
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    c0, c1 = size / 2, size / 2
    # centre tint (pale) -> rim (white-ish), fading alpha outward
    inner = _lerp(color, (255, 255, 255), 0.72)   # pale centre (keeps some hue)
    outer = _lerp(color, (255, 255, 255), 0.93)    # near-white rim
    for i in range(samples, 0, -1):
        rr = r * i / samples
        t = i / samples
        col = _lerp(inner, outer, t)
        a = int(175 * (1 - t) + 45)                # more opaque centre, faint rim
        d.ellipse([c0 - rr, c1 - rr, c0 + rr, c1 + rr], fill=(*col, a))
    # thin accent ring at the rim
    d.ellipse([c0 - r, c1 - r, c0 + r, c1 + r], outline=(*color, 150), width=3)
    canvas.alpha_composite(tile, (int(cx - size / 2), int(cy - size / 2)))


#: colorful bottom-corner ribbon palette (hero.png's deep teal + navy + gold)
RIBBON_TEAL = (18, 82, 100)
RIBBON_NAVY = (16, 52, 80)
RIBBON_GOLD = (201, 158, 72)


def _crest(w, h, x_end, y0, amp, phase, mirror=False, n=140):
    """A smooth wave crest from the corner: from (0, h*y0) descending to
    (w*x_end, h), perturbed by a gentle sine. mirror=True builds it from the
    right edge instead."""
    pts = []
    for i in range(n + 1):
        t = i / n
        y = h * y0 + (h - h * y0) * (t ** 1.7) + amp * math.sin(t * math.pi * 1.3 + phase)
        x = w * x_end * t
        pts.append((w - x if mirror else x, y))
    return pts


def draw_corner_ribbon(canvas: Image.Image, ss: int = 3) -> None:
    """Draw hero.png's colorful flowing ribbon in the BOTTOM-LEFT corner (a bold
    layered teal/navy wave edged with gold curves) plus a slim mirrored gold
    accent wave in the bottom-right. Rendered at `ss`x supersample and
    downscaled with LANCZOS so the crest edges are smoothly antialiased rather
    than jagged. Drawn onto the bg; the spoke text is rendered afterwards and
    stays clear of the far corners."""
    w, h = canvas.size
    W, H = w * ss, h * ss
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # --- bottom-left: navy back layer, teal front layer, two gold crest curves.
    # Kept low enough (crests start ~0.91H) to sit UNDER the lifted spoke text. ---
    navy = _crest(W, H, 0.60, 0.930, 12 * ss, 0.5)
    d.polygon([(0, H)] + navy + [(navy[-1][0], H)], fill=(*RIBBON_NAVY, 255))
    teal = _crest(W, H, 0.54, 0.950, 9 * ss, 0.0)
    d.polygon([(0, H)] + teal + [(teal[-1][0], H)], fill=(*RIBBON_TEAL, 255))
    d.line(_crest(W, H, 0.55, 0.944, 9 * ss, 0.0), fill=(*RIBBON_GOLD, 255), width=4 * ss, joint="curve")
    d.line(_crest(W, H, 0.58, 0.924, 11 * ss, 0.35), fill=(*RIBBON_GOLD, 170), width=2 * ss, joint="curve")

    # --- bottom-right: slim mirrored gold accent (thin, no heavy fill) ---
    d.line(_crest(W, H, 0.34, 0.955, 7 * ss, 0.2, mirror=True), fill=(*RIBBON_GOLD, 230), width=3 * ss, joint="curve")
    d.line(_crest(W, H, 0.30, 0.975, 6 * ss, 0.6, mirror=True), fill=(*RIBBON_TEAL, 210), width=5 * ss, joint="curve")

    # shift the whole ribbon 5px down (bottom 5px clip off-canvas) so it hugs the
    # very bottom edge a touch more
    canvas.alpha_composite(layer.resize((w, h), Image.LANCZOS), (0, 5))
