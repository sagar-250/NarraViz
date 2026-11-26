"""Parametric geometry for the card_00-derived hero card: a LEFT-aligned title
block (big serif heading with a colored key-stat, a two-line subtitle, and a
source line under a short accent rule) above a row of exactly FIVE spokes, each
a soft gradient bubble + generated icon, a numbered node on the wavy connector,
a colored 2-line title with a colored underline, and a short stat line with a
colored key-stat.

The spoke row is asset-locked to card_00.png: the five bubble x-centres come
from hero_asset.CIRCLE_CX_PX and the wavy connector + numbered nodes are a fixed
crop (hero_asset.paste_connector), so N is pinned at 5 -- same approach as
template/dashboard's ribbon. All fractions measured off card_00.png (1536x1024).
"""
import hero_asset as ha

DEFAULT_W, DEFAULT_H = 1536, 1024
N_SPOKES = ha.N_SPOKES               # 5, fixed by the connector asset

# --- title block (CENTERED, hero.png structure: a big serif heading with a
# colored key-stat, a gold divider rule + centre diamond, a colored eyebrow
# subtitle, and a gray intro line. Centring frees BOTH side margins for the two
# side illustrations. ---
TITLE_HEADING_FRAC = dict(cx=0.5, cy=0.190, w=0.76, h=0.210)
# subtitle box is narrowed (w=0.60) + taller (h=0.12) so the eyebrow wraps to
# TWO lines at a larger size, filling the space above the spoke row
TITLE_SUBTITLE_FRAC = dict(cx=0.5, cy=0.395, w=0.60, h=0.120)
TITLE_TEXT_FRAC = dict(cx=0.5, cy=0.470, w=0.80, h=0.046)
#: gold divider rule + centre diamond between heading and subtitle (drawn by
#: composite_hero, not text)
DIVIDER_Y = 0.320
DIVIDER_HALF_W = 0.150

#: two side illustrations flanking the centred title (type "decor"): one in the
#: upper-left margin, one in the upper-right, each a vivid topic scene. Both are
#: kept in the UPPER area (bottoms ~0.46) so they clear the spoke row (bubbles
#: start ~0.47).
SIDE_DECOR_LEFT_FRAC = dict(cx=0.086, cy=0.265, w=0.215, h=0.35)
SIDE_DECOR_RIGHT_FRAC = dict(cx=0.935, cy=0.165, w=0.215, h=0.42)

#: two small illustrations flanking the bottom ribbon (type "decor"), echoing
#: timeline's banner_decor_left/right bookends. The spoke title/text columns
#: span almost the full width (spoke_0/spoke_4's own text boxes reach to
#: x=66px/1466px), so there is no room to flank them at spoke-row height --
#: these sit BELOW the spoke text instead, in the ribbon band itself
#: (y 0.908..1.0, clear of SPOKE_TEXT_CY+H/2), tucked into the outer corners
#: past the last bubble on each side. Pasted with the same opaque
#: colour-keeping treatment as the spoke icons (not the translucent wash the
#: top side decors use) so they read against the ribbon's dark navy/teal fill
#: on the left, not just a white field.
BOTTOM_DECOR_LEFT_FRAC = dict(cx=0.075, cy=0.955, w=0.13, h=0.078)
BOTTOM_DECOR_RIGHT_FRAC = dict(cx=0.925, cy=0.955, w=0.13, h=0.078)

# --- spoke row (asset-locked to the five card_00 bubbles) ---
SPOKE_ICON_CY = ha.CIRCLE_CY_PX / DEFAULT_H          # ~0.561
SPOKE_ICON_W = ha.ICON_BOX_PX / DEFAULT_W            # ~0.109
SPOKE_ICON_H = ha.ICON_BOX_PX / DEFAULT_H            # ~0.164
# bold title under the connector, colored per spoke, BOTTOM-valigned so 1- and
# 2-line titles share one baseline (box bottom ~0.791); a 2-line title overflows
# upward to ~0.72 (clears the connector at 0.71), a 1-line title sits on the
# baseline. render_text_hero draws the colored underline just below the shared
# baseline, and the stat text sits below that.
SPOKE_TITLE_CY = 0.762
SPOKE_TITLE_H = 0.058
# short stat line (up to 3 lines) below the underline; kept clear of the
# colorful bottom-left ribbon (crest ~0.91H).
SPOKE_TEXT_CY = 0.862
SPOKE_TEXT_H = 0.092
#: per-spoke column width for the title/text boxes -- under the ~0.185 circle
#: pitch so neighbours don't touch
SPOKE_W = 0.172


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def column_positions(n: int = N_SPOKES) -> list[float]:
    """x-fractions of the five card_00 bubble centres. Asset-locked, so `n` must
    equal N_SPOKES -- the connector nodes are baked at these x's."""
    if n != N_SPOKES:
        raise ValueError(f"the hero connector has exactly {N_SPOKES} nodes; got n={n}")
    return [cx / DEFAULT_W for cx in ha.CIRCLE_CX_PX]


def generate_hero_layout(n_spokes: int = N_SPOKES, W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    boxes = []

    def add(role, box_type, cx, cy, w, h):
        boxes.append({"box_2d": _box_from_center(cx, cy, w, h),
                      "label": "", "type": box_type, "role": role})

    def add_c(role, box_type, frac):
        add(role, box_type, frac["cx"], frac["cy"], frac["w"], frac["h"])

    add_c("title_heading", "header", TITLE_HEADING_FRAC)
    add_c("title_subtitle", "header", TITLE_SUBTITLE_FRAC)
    add_c("title_text", "text", TITLE_TEXT_FRAC)
    add_c("side_decor_left", "decor", SIDE_DECOR_LEFT_FRAC)
    add_c("side_decor_right", "decor", SIDE_DECOR_RIGHT_FRAC)
    add_c("bottom_decor_left", "decor", BOTTOM_DECOR_LEFT_FRAC)
    add_c("bottom_decor_right", "decor", BOTTOM_DECOR_RIGHT_FRAC)

    for i, cx in enumerate(column_positions(n_spokes)):
        add(f"spoke_icon_{i}", "icon", cx, SPOKE_ICON_CY, SPOKE_ICON_W, SPOKE_ICON_H)
        add(f"spoke_subheading_{i}", "header", cx, SPOKE_TITLE_CY, SPOKE_W, SPOKE_TITLE_H)
        add(f"spoke_text_{i}", "text", cx, SPOKE_TEXT_CY, SPOKE_W, SPOKE_TEXT_H)

    return boxes


def _overlaps(a, b):
    return not (a[3] <= b[1] or a[1] >= b[3] or a[2] <= b[0] or a[0] >= b[2])


if __name__ == "__main__":
    layout = generate_hero_layout()
    expected = 3 + 2 + 2 + 3 * N_SPOKES    # 3 title + 2 side decor + 2 bottom decor + 3 per spoke
    assert len(layout) == expected, f"got {len(layout)}, expected {expected}"
    for b in layout:
        ymin, xmin, ymax, xmax = b["box_2d"]
        assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, b
    assert len({b["role"] for b in layout}) == len(layout), "dup role"

    # icon boxes centred on the bubbles, and the fitted icon stays inside
    rendered_half = ha.ICON_BOX_PX * (1 - ha.ICON_MARGIN_FRAC) / 2
    assert rendered_half <= ha.CIRCLE_R_PX, "icon larger than bubble"
    for i, cx_px in enumerate(ha.CIRCLE_CX_PX):
        ymin, xmin, ymax, xmax = next(b["box_2d"] for b in layout if b["role"] == f"spoke_icon_{i}")
        assert abs((xmin + xmax) / 2 / 1000 * DEFAULT_W - cx_px) <= 1, f"spoke_icon_{i} cx"
        assert abs((ymin + ymax) / 2 / 1000 * DEFAULT_H - ha.CIRCLE_CY_PX) <= 1, f"spoke_icon_{i} cy"

    # spoke title/text rows sit below the connector and don't overlap neighbours
    conn_bottom = ha.CONN_Y1 / DEFAULT_H * 1000
    title_top = min(b["box_2d"][0] for b in layout if b["role"].startswith("spoke_subheading_"))
    assert title_top > conn_bottom, f"title {title_top} overlaps connector {conn_bottom}"
    for prefix in ("spoke_subheading_", "spoke_text_"):
        row = [b for b in layout if b["role"].startswith(prefix)]
        for a, c in zip(row, row[1:]):
            assert not _overlaps(a["box_2d"], c["box_2d"]), f"{a['role']} overlaps {c['role']}"

    print(f"{len(layout)} boxes OK  (connector ends {conn_bottom:.0f}, title top {title_top})")
    try:
        generate_hero_layout(4)
    except ValueError as e:
        print(f"n=4 correctly rejected: {e}")
    else:
        raise AssertionError("n=4 should be rejected")
