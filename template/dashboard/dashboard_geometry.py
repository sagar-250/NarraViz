"""Parametric geometry for the "KPI dashboard" archetype (corner badge +
title/subtitle + section kicker, a row of numbered process steps, a
line chart + donut chart with legend, a 3x2 stat grid, and a footer banner),
hand-estimated from ../../info.png. Mirrors comparison_geometry.py's
approach: box_2d permille [ymin,xmin,ymax,xmax], `type` for the text
renderer (header/text/icon), and a stable `role` field independent of label
text.

Unlike comparison/hub, there's no ER-grounded reference JSON for info.png,
so there's no load_handplaced_reference() here -- fractions below are
calibrated by eye against info.png via preview_dashboard_bboxes.py and then
refined against the actual composite/render output, same loop used for
hero_geometry.py earlier.

The step row is NO LONGER a dynamic dimension: it is a fixed crop of info.png's
gradient ribbon-arrow (ribbon_asset.py / assets/ribbon_6step.png) whose six
numbered circles are baked into the pixels, so the step count is pinned at 6
and the step x-positions come from the asset's measured circle centers rather
than being spread across an x-range (column_positions()/column_width() are
gone). This mirrors what template/timeline did with card_02.png. The chart
section (1 line chart + 1 donut chart, structurally different from each other
so not a repeated N_CHARTS block like comparison's) and the stat grid (3 top
with a number + 3 bottom without one, matching info.png's two visually
distinct rows) are both fixed-count, same precedent as comparison's fixed
N_STATS/N_CHARTS. The footer banner gains two mirrored translucent decor
bookends flanking a re-centred heading/text pair -- the same closing-banner
treatment template/timeline uses (per the "lower banner like timeline"
decision).
"""
from pathlib import Path

import ribbon_asset as ra

DEFAULT_W, DEFAULT_H = 1536, 1024

# --- title block (fixed) -- no separate kicker_label above the headline;
# title_heading sits higher (into the space that freed up) and
# title_subtitle is wider (right edge pushed out toward the card's general
# right margin) and taller (bigger font). ---
CARD_BADGE_FRAC = dict(cx=0.048, cy=0.071, w=0.06, h=0.085)
# widened+heightened (was w=0.66,h=0.06) and shifted right slightly (cx
# 0.421->0.43) to keep clearance from card_badge's right edge, so the bigger
# BOOSTED_HEADER cap below actually has room to render larger.
TITLE_HEADING_FRAC = dict(cx=0.43, cy=0.046, w=0.69, h=0.075)
# left edge pinned to the heading's own left edge (0.085) so the subtitle lines
# up directly under "AI Monetization ..." instead of starting ~15px further
# right. Both are left-aligned; cx = 0.085 + w/2.
TITLE_SUBTITLE_FRAC = dict(cx=0.5075, cy=0.098, w=0.845, h=0.07)
# widened (w 0.32->0.62, left edge held at ~0.034) so the kicker fits on ONE
# line instead of wrapping to two cramped lines top-left; nudged down slightly
# to clear the 2-line subtitle above it.
SECTION_KICKER_FRAC = dict(cx=0.344, cy=0.156, w=0.62, h=0.042)

# --- step row (asset-locked, see ribbon_asset.py) ---
# The step row is a fixed RGBA crop of info.png's gradient ribbon-arrow whose
# six numbered circles are baked into the pixels, so N_STEPS is pinned at 6 and
# the step x-positions come from the asset's measured circle centers rather than
# being spread across an x-range -- geometry and artwork cannot drift apart.
N_STEPS = ra.N_STEPS               # 6, fixed by the asset
#: icon boxes sit inside the ribbon's white circles (the box already IS the
#: circle interior, so composite_dashboard pastes these at the box size with no
#: badge scale-up)
STEP_ICON_CY = ra.CIRCLE_CY_PX / DEFAULT_H          # ~0.287
STEP_ICON_W = ra.ICON_BOX_PX / DEFAULT_W            # ~0.081
STEP_ICON_H = ra.ICON_BOX_PX / DEFAULT_H            # ~0.121
STEP_ICON_FRAC = (STEP_ICON_W, STEP_ICON_H)
# heading + caption rows sit in the gap between the ribbon band's bottom
# (~0.357) and the chart title below it (chart_title_0 top ~0.506, after the
# whole chart/stat block was shifted down to make room). The two rows are
# group-sized and valigned (heading bottom-flush, caption top-flush, see
# render_text_dashboard.py) so each grows away from the other off a fixed
# baseline rather than into it -- a 2-line caption ("Licensed data +
# indemnification") now has clear space below before the chart/stat section.
STEP_HEADING_CY = 0.400
STEP_HEADING_H = 0.046
STEP_TEXT_CY = 0.450
STEP_TEXT_H = 0.036
#: per-step column width for the heading/caption boxes -- just under the
#: tightest circle pitch (circles 4-5 are 222px = 0.1445 apart) so adjacent
#: columns don't touch
STEP_W = 0.140

# --- chart block (fixed: 1 line chart + 1 donut chart, structurally
# different from each other) ---
GRAPH_0_FRAC = dict(cx=0.241, cy=0.618, w=0.436, h=0.150)
# chart_title's uniform group font size is picked by fit_width() (box WIDTH
# only, height-blind -- see render_text_04_white.fit_width), so a 2-line
# wrap at the group's max size (24px) can render taller than either title
# box's own declared h and spill symmetrically past its box's vertical
# center. chart_title_1 collided with chart_subtitle_1 below it this way
# (~8px clearance) -- fixed by widening the cy gap between title_1 and
# subtitle_1 (not by shrinking box h, which fit_width ignores) -- title
# moved up, subtitle moved down, ~60px of center-to-center clearance now
# vs. ~34px before.
# chart_title_0 had the same 2-line-wrap problem, but from the OTHER
# direction: its narrow box (w=0.16) forced "Guest Service Innovations Over
# Time" onto 2 lines, and that 2-line block's height exactly filled the gap
# between the step-row divider rule above and graph_0's top edge below --
# zero slack on either side, so nudging cy either way just traded an
# overlap on one edge for an overlap on the other. Fixed by widening the
# box (left edge held fixed, right edge extended to match graph_0's own
# width/right-edge below it) so the title fits on ONE line instead of two,
# which shrinks its rendered block height enough to open real clearance on
# both sides -- the cy nudge below is just a small additional buffer now
# that there's slack to spend.
# All three left-aligned; their box LEFT edge is pinned to 0.034 (== the section
# kicker / title / subtitle left margin, ~57px rendered) so "Digital Media ARR"
# and "Revenue mix" line up under "From free trial ..." at the top instead of
# sitting ~25px further left on their own margin.
# chart_title_1/subtitle_1 (the donut's "Revenue mix" label) are a LEFT-side
# label beside the compact donut, so their stacked block is vertically CENTERED
# on the donut's own center (GRAPH_1_FRAC cy 0.808): title just above it,
# subtitle just below, block midpoint == donut cy.
CHART_TITLE_0_FRAC = dict(cx=0.252, cy=0.520, w=0.436, h=0.028)
CHART_TITLE_1_FRAC = dict(cx=0.099, cy=0.767, w=0.13, h=0.05)
CHART_SUBTITLE_1_FRAC = dict(cx=0.099, cy=0.819, w=0.13, h=0.03)
# width grown 0.143->0.30 (left edge held fixed, so it grows rightward into
# the previously-empty gap before the stat grid's vertical divider at
# ~0.477) -- was sized to match chart_2 as a SQUARE-ish donut, which left a
# bar chart's 3 short category bars looking cramped with a lot of dead
# graph_1 (the donut) is a SQUARE box on the LEFT of the chart-2 row -- w/h are
# equal in PIXELS (0.092*1536 == 0.138*1024 == 141px) so the donut renders as a
# true circle, not an ellipse, and the legend sits clear to its right (LEGEND_CX
# below) instead of on top of it. The donut generators must be called with a
# SQUARE canvas (width_px == height_px) to match; a wide canvas draws a small
# circle floating in dead space that the legend then overlaps.
# cx chosen so the donut's own center sits at the midpoint between the "Revenue
# mix" label block on its left (right edge ~0.143) and the legend swatches on its
# right (left edge ~0.303), i.e. equal gaps on both sides.
GRAPH_1_FRAC = dict(cx=0.223, cy=0.793, w=0.104, h=0.156)

# legend sits to the RIGHT of the donut (donut right edge ~0.287; legend text
# box left ~0.315 after its swatch), close to it but not overlapping, and stops
# short of the chart/stat vertical divider (~0.477).
LEGEND_CX = 0.385
LEGEND_W = 0.14
LEGEND_H = 0.028
N_LEGEND = 3  # matches N_SLICES in fill_dashboard_content.py


def legend_cys(n: int = N_LEGEND) -> list[float]:
    """n legend-row y-centers, evenly spaced across graph_1's own vertical
    extent (each row centered in its own n-th slice of the graph's height),
    so the legend always tracks however tall/short the donut chart box is
    instead of a fixed static start+step."""
    top = GRAPH_1_FRAC["cy"] - GRAPH_1_FRAC["h"] / 2
    step = GRAPH_1_FRAC["h"] / n
    return [top + step * (i + 0.5) for i in range(n)]

# --- stat grid (fixed 3 top-with-number + 3 bottom-icon-and-label) ---
# The 3 columns evenly TILE the band from the chart/stat vertical divider
# (~0.477 / x=732) to the step-row horizontal line's right end (0.959 / x=1473),
# so each column is one equal third and the rightmost section's right edge lands
# exactly on the end of that top line (centres = 0.477 + third*(i+0.5)).
STAT_CX = [0.557, 0.718, 0.879]
STAT_COL_W = 0.14
# bottom_label gets its own (slightly wider) width -- unlike stat_number/
# stat_label above it, it's alone in its row with no sibling box competing
# for headroom, so it can safely run a hair wider than STAT_COL_W (up to
# just short of the ~0.152 gap between adjacent STAT_CX columns) to give its
# fit_width group size more room before hitting the width cap.
BOTTOM_LABEL_W = 0.146

# whole stat block (icon/number/label rows + bottom icon/label rows) shifted
# up 0.02 as a unit -- same relative internal spacing, just moved up to open
# more breathing room below toward the banner.
STAT_ICON_CY = 0.555
STAT_ICON_FRAC = (0.062, 0.088)
# stat_number pulled up closer to stat_icon and its box shrunk -- stat_number
# is a HEADER_GROUPS/fit_width role (height-blind), so the shorter box
# doesn't affect its rendered font size, only its footprint/position.
# stat_label nudged up to match so its own gap to stat_number stays
# consistent.
STAT_NUMBER_CY = 0.620
STAT_NUMBER_H = 0.032
STAT_LABEL_CY = 0.667
STAT_LABEL_H = 0.03

# icon nudged up, label nudged down -- opens up real clearance between the
# two (previously their boxes nearly touched, ~0px gap) instead of just
# leaving it to whatever slack happened to exist in each glyph's own
# rendered height.
BOTTOM_ICON_CY = 0.768
BOTTOM_ICON_FRAC = (0.058, 0.082)
BOTTOM_LABEL_CY = 0.845
BOTTOM_LABEL_H = 0.05

# --- footer banner (fixed) -- heading/text stack vertically and are centered,
# now flanked by two mirrored translucent decor bookends (the "lower banner
# like timeline" treatment). The heading/text columns are narrowed to w=0.52
# (from the old near-full-width 0.42/0.97) to clear the bookends, exactly like
# template/timeline's banner; the two decor boxes define the pale panel's
# horizontal extent in composite_dashboard.bake_banner_band(). heading is
# bottom-valigned and text top-valigned (see render_text_dashboard.py) so each
# grows away from the other off a fixed baseline.
BANNER_HEADING_FRAC = dict(cx=0.5, cy=0.920, w=0.52, h=0.050)
BANNER_TEXT_FRAC = dict(cx=0.5, cy=0.958, w=0.52, h=0.050)
# Bookends mirrored about the card centre, sitting on the banner panel with a
# ~0.03 gap either side of the 0.24..0.76 text column. Their y-range (centred on
# the banner) sets where the pale panel's top edge lands -- shrunk (h 0.12->0.086)
# and lowered so the panel is shorter from the top, per "there's space above the
# banner content."
BANNER_DECOR_LEFT_FRAC = dict(cx=0.115, cy=0.945, w=0.155, h=0.086)
BANNER_DECOR_RIGHT_FRAC = dict(cx=0.885, cy=0.945, w=0.155, h=0.086)


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def column_positions(n: int = N_STEPS) -> list[float]:
    """x-fractions of the ribbon asset's six circle centers.

    Asset-locked, so `n` is only accepted to keep the old call signature and
    must equal N_STEPS -- the circles are baked into ribbon_6step.png's pixels
    and cannot be re-spaced."""
    if n != N_STEPS:
        raise ValueError(
            f"the ribbon asset has exactly {N_STEPS} circles baked in; got n_steps={n}")
    return [cx / DEFAULT_W for cx in ra.CIRCLE_CX_PX]


def generate_dashboard_layout(n_steps: int = N_STEPS, W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    boxes = []

    def add(role, box_type, cx, cy, w, h):
        boxes.append({
            "box_2d": _box_from_center(cx, cy, w, h),
            "label": "",
            "type": box_type,
            "role": role,
        })

    t = CARD_BADGE_FRAC
    add("card_badge", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_HEADING_FRAC
    add("title_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_SUBTITLE_FRAC
    add("title_subtitle", "text", t["cx"], t["cy"], t["w"], t["h"])
    t = SECTION_KICKER_FRAC
    add("section_kicker", "header", t["cx"], t["cy"], t["w"], t["h"])

    icon_w, icon_h = STEP_ICON_FRAC
    for i, cx in enumerate(column_positions(n_steps)):
        add(f"step_icon_{i}", "icon", cx, STEP_ICON_CY, icon_w, icon_h)
        add(f"step_heading_{i}", "header", cx, STEP_HEADING_CY, STEP_W, STEP_HEADING_H)
        add(f"step_text_{i}", "text", cx, STEP_TEXT_CY, STEP_W, STEP_TEXT_H)

    t = CHART_TITLE_0_FRAC
    add("chart_title_0", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = GRAPH_0_FRAC
    add("graph_0", "graph", t["cx"], t["cy"], t["w"], t["h"])
    t = CHART_TITLE_1_FRAC
    add("chart_title_1", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = CHART_SUBTITLE_1_FRAC
    add("chart_subtitle_1", "text", t["cx"], t["cy"], t["w"], t["h"])
    t = GRAPH_1_FRAC
    add("graph_1", "graph", t["cx"], t["cy"], t["w"], t["h"])
    for j, cy in enumerate(legend_cys()):
        add(f"legend_label_{j}", "text", LEGEND_CX, cy, LEGEND_W, LEGEND_H)

    for k, cx in enumerate(STAT_CX):
        add(f"stat_icon_{k}", "icon", cx, STAT_ICON_CY, *STAT_ICON_FRAC)
        add(f"stat_number_{k}", "header", cx, STAT_NUMBER_CY, STAT_COL_W, STAT_NUMBER_H)
        add(f"stat_label_{k}", "text", cx, STAT_LABEL_CY, STAT_COL_W, STAT_LABEL_H)
    for m, cx in enumerate(STAT_CX):
        add(f"bottom_icon_{m}", "icon", cx, BOTTOM_ICON_CY, *BOTTOM_ICON_FRAC)
        add(f"bottom_label_{m}", "text", cx, BOTTOM_LABEL_CY, BOTTOM_LABEL_W, BOTTOM_LABEL_H)

    # two translucent decor bookends define the banner panel's extent (composite
    # bakes the pale panel across them), with the heading/text re-centred between
    b = BANNER_DECOR_LEFT_FRAC
    add("banner_decor_left", "decor", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_DECOR_RIGHT_FRAC
    add("banner_decor_right", "decor", b["cx"], b["cy"], b["w"], b["h"])
    t = BANNER_HEADING_FRAC
    add("banner_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = BANNER_TEXT_FRAC
    add("banner_text", "text", t["cx"], t["cy"], t["w"], t["h"])

    return boxes


def _overlaps(a, b):
    return not (a[3] <= b[1] or a[1] >= b[3] or a[2] <= b[0] or a[0] >= b[2])


if __name__ == "__main__":
    # only one step count is legal now -- the ribbon asset's circles are fixed
    layout = generate_dashboard_layout()
    # 4 title/badge + 3 per step + 5 chart + 3 legend + 9 stat-top + 6 stat-bottom
    # + banner (2 decor bookends + heading + text)
    expected = 4 + 3 * N_STEPS + 5 + 3 + 9 + 6 + 4
    assert len(layout) == expected, f"got {len(layout)}, expected {expected}"
    for b in layout:
        ymin, xmin, ymax, xmax = b["box_2d"]
        assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, b
    roles = [b["role"] for b in layout]
    assert len(set(roles)) == len(roles), "duplicate role"

    # each icon box must be centred on its ribbon circle, and the icon rendered
    # into it must stay within the whited-out disc (icon_fill insets by
    # ICON_MARGIN_FRAC, so the box is deliberately a little wider than the disc)
    rendered_half = ra.ICON_BOX_PX * (1 - ra.ICON_MARGIN_FRAC) / 2
    assert rendered_half <= ra.WHITEOUT_R_PX, (
        f"rendered icon half-extent {rendered_half} exceeds white disc {ra.WHITEOUT_R_PX}")
    for i, cx_px in enumerate(ra.CIRCLE_CX_PX):
        ymin, xmin, ymax, xmax = next(
            b["box_2d"] for b in layout if b["role"] == f"step_icon_{i}")
        box_cx = (xmin + xmax) / 2 / 1000 * DEFAULT_W
        box_cy = (ymin + ymax) / 2 / 1000 * DEFAULT_H
        assert abs(box_cx - cx_px) <= 1, f"step_icon_{i} cx {box_cx} != circle {cx_px}"
        assert abs(box_cy - ra.CIRCLE_CY_PX) <= 1, (
            f"step_icon_{i} cy {box_cy} != circle {ra.CIRCLE_CY_PX}")

    # the ribbon circles must clear the heading row below, and the caption row
    # must clear the chart title below it
    circle_bottom = (ra.CIRCLE_CY_PX + ra.CIRCLE_R_PX) / DEFAULT_H * 1000
    heading_top = min(b["box_2d"][0] for b in layout if b["role"].startswith("step_heading_"))
    text_bottom = max(b["box_2d"][2] for b in layout if b["role"].startswith("step_text_"))
    chart_title_top = next(b["box_2d"][0] for b in layout if b["role"] == "chart_title_0")
    assert heading_top > circle_bottom, f"heading row {heading_top} overlaps circles {circle_bottom}"
    assert text_bottom <= chart_title_top, (
        f"caption row {text_bottom} overlaps chart_title_0 {chart_title_top}")

    # no two boxes in the same indexed step row may overlap each other
    for prefix in ("step_icon_", "step_heading_", "step_text_"):
        row = [b for b in layout if b["role"].startswith(prefix)]
        for a, c in zip(row, row[1:]):
            assert not _overlaps(a["box_2d"], c["box_2d"]), f"{a['role']} overlaps {c['role']}"

    # banner bookends must not sit on the heading/text text columns
    for side in ("left", "right"):
        decor = next(b["box_2d"] for b in layout if b["role"] == f"banner_decor_{side}")
        for role in ("banner_heading", "banner_text"):
            tb = next(b["box_2d"] for b in layout if b["role"] == role)
            assert not _overlaps(decor, tb), f"banner_decor_{side} overlaps {role}"

    print(f"{len(layout)} boxes OK  (circles end {circle_bottom:.0f}, "
          f"heading {heading_top}, caption ends {text_bottom}, chart title {chart_title_top})")

    try:
        generate_dashboard_layout(7)
    except ValueError as e:
        print(f"n_steps=7 correctly rejected: {e}")
    else:
        raise AssertionError("n_steps=7 should have been rejected")
