"""Geometry constants for the info.png-derived gradient ribbon-arrow step row,
plus the paste helper that stamps it onto a background, plus the six per-step
accent colors sampled from the ribbon's own circles.

This is the dashboard template's analogue of template/timeline/ribbon_asset.py.
It is a SEPARATE asset (and a separate small module) rather than a shared one:
info.png's ribbon is colored and spaced differently from card_02.png's (six
circles at an irregular ~230px pitch vs. card_02's exact 240px, a lighter cream
page background, a bolder arrowhead, and its own six-color gradient), so the
constants and the cropped PNG are specific to info.png.

The ribbon is NOT drawn procedurally -- it is a fixed RGBA crop taken straight
out of info.png by extract_ribbon_asset.py, with the six illustrated icons
inside its circles whited out so our own generated icons can be pasted into the
cleared slots. Because the six circles are baked into the asset's pixels, the
step count is pinned at 6 and the step x-positions are asset-locked:
dashboard_geometry.py imports CIRCLE_CX_PX from here rather than spreading N
steps across an x-range, so the geometry and the artwork can never drift apart.

Every value below was measured off info.png (1536x1024) -- see
extract_ribbon_asset.py for how, and re-measure there if the asset is ever
re-cropped.
"""
from pathlib import Path

from PIL import Image

# --- source-image measurements (info.png, 1536x1024) ---
SRC_W, SRC_H = 1536, 1024
#: y-range of the crop: a few px above the badge tops (218) down to a few px
#: below the circle bottoms (~359), staying clear of the italic kicker line above
#: (ink ends ~y=200) and the step-title text below (starts ~y=375). The exterior
#: flood-fill in extract_ribbon_asset.py relies on the crop's top and bottom rows
#: being pure background all the way across; stray kicker specks that do bleed in
#: are dropped by its final connected-component pass.
BAND_Y0, BAND_Y1 = 200, 366
BAND_H = BAND_Y1 - BAND_Y0            # 166

N_STEPS = 6                            # baked into the asset -- do not change
#: circle centers, measured off info.png (NOT a formula -- the pitch is
#: irregular, ~222-233px between neighbours). Each circle sits in the GAP between
#: two gradient connecting-bar segments; these are the gap midpoints. NOTE the
#: numbered badge chip sits ~50px to the LEFT of its circle, so the circle center
#: is well to the right of the badge -- don't confuse the two when re-measuring.
CIRCLE_CX_PX = [170, 402, 632, 865, 1087, 1320]
CIRCLE_CY_PX = 294                     # in SOURCE-image coords
#: ring outer radius ~64, inner ~56 (ring ~8px thick, measured radially)
CIRCLE_R_PX = 64
#: white-out disc must stay inside the ring (inner edge ~56) so the colored ring
#: survives
WHITEOUT_R_PX = 52
#: force-opaque disc. Sits just INSIDE the ring's outer edge (~64) so the ring's
#: own antialiased outer edge is still handled by the soft alpha key -- pushing
#: this past the ring would leave a hard 1px halo around each circle.
OPAQUE_R_PX = 62
#: numbered badge chips, a rounded pill offset up-and-LEFT of each circle center
#: (measured center (cx-50, 238), pill ~58x40)
BADGE_DX_PX = -50
BADGE_CY_PX = 238
BADGE_CX_PX = [cx + BADGE_DX_PX for cx in CIRCLE_CX_PX]
#: force-opaque ellipse for the badges, inside their antialiased rim (pill is
#: wider than tall, so this is elliptical rather than a disc)
BADGE_OPAQUE_RX_PX = 29
BADGE_OPAQUE_RY_PX = 20

#: info.png's page background tint -- the alpha key is measured against this, NOT
#: against pure white
PAGE_BG = (252, 250, 246)

#: side of the square box a generated icon gets fitted into, inside a circle.
#: The whited-out interior is ~104px across; icon_fill.fit_icon_to_box insets by
#: ICON_MARGIN_FRAC, so 124 * 0.75 = 93px rendered sits comfortably inside the
#: WHITEOUT_R_PX=52 disc (half-extent 46.5 < 52).
ICON_BOX_PX = 124
#: mirrors icon_fill.fit_icon_to_box()'s default margin_frac -- the fraction of
#: the box the fitted icon does NOT occupy
ICON_MARGIN_FRAC = 0.25

#: Per-step accent colors, sampled from each circle's ring/badge fill in info.png
#: and darkened slightly for text legibility on white (same treatment as
#: template/common/spoke_palette.py's card_02 ramp). Drives both the step-heading
#: text color (render_text_dashboard.py) and any accent-keyed divider
#: (composite_dashboard.py). NOT written into spoke_palette.SPOKE_PALETTE -- that
#: shared list is card_02's navy->gold ramp used by timeline/hub/comparison, a
#: different palette that must stay put.
ACCENT_COLORS = [
    (33, 88, 214),    # 1 blue
    (28, 128, 216),   # 2 lighter blue / cyan
    (100, 62, 194),   # 3 purple
    (220, 52, 108),   # 4 pink / coral
    (10, 132, 137),   # 5 teal
    (222, 101, 28),   # 6 orange
]

ASSET_PATH = Path(__file__).parent / "assets" / "ribbon_6step.png"


def circle_cy_in_band() -> int:
    """Circle center y expressed in the ASSET's own coordinate space."""
    return CIRCLE_CY_PX - BAND_Y0


def load_ribbon() -> Image.Image:
    if not ASSET_PATH.exists():
        raise FileNotFoundError(
            f"{ASSET_PATH} missing -- run: python3 extract_ribbon_asset.py")
    return Image.open(ASSET_PATH).convert("RGBA")


def paste_ribbon(canvas: Image.Image) -> Image.Image:
    """alpha_composite the ribbon onto an RGBA canvas at its measured y offset.
    Scales the asset if the canvas isn't the reference 1536x1024, so the ribbon
    keeps tracking the fractional geometry."""
    ribbon = load_ribbon()
    w, h = canvas.size
    y = BAND_Y0
    if (w, h) != (SRC_W, SRC_H):
        sx, sy = w / SRC_W, h / SRC_H
        ribbon = ribbon.resize((max(1, round(ribbon.width * sx)),
                                 max(1, round(ribbon.height * sy))), Image.LANCZOS)
        y = round(BAND_Y0 * sy)
    canvas.alpha_composite(ribbon, (0, y))
    return canvas
