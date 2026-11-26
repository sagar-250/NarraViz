"""Parametric geometry for the "two-column comparison + VS divider + KPI
stats + 3 charts + banner" archetype (template three), calibrated from
schnell/card_03_boxes_er.json / card_03.png. Mirrors hub_geometry.py's and
timeline_geometry.py's approach: box_2d permille [ymin,xmin,ymax,xmax],
`type` for the text renderer (header/text/icon), a `marker` type for the
plain dot spine (composited directly, not FLUX-generated), a `graph` type
the compositor handles specially, and a stable `role` field independent of
label text.

Supports a dynamic number of comparison rows per column (n_rows); stat count
is fixed at 3 and chart count is fixed at 3 (1 "growth" before/after chart +
2 bar charts), matching the reference exactly.

The left column's rows have a small vertical "spine" of dot markers beside
their icons (card_03's "Timeline node" boxes); the right column does not --
this asymmetry is intentional and taken directly from the reference.
"""
from pathlib import Path

DEFAULT_W, DEFAULT_H = 1536, 1024

# --- title block (fixed). No kicker label above the heading -- the heading
# now sits where the kicker used to start, and the vertical space that freed
# up (delta = 0.046, the old kicker-to-heading offset) is pushed down into
# the chart row's height below instead of left empty. ---
# kicker (eyebrow) above the heading, with gold diamond flourishes drawn on
# each side by composite_comparison (comparision.png's "Luxury Travel Trends").
# The heading is TOP-valigned in its box (render_text_comparison) so it sits
# right under the kicker with a small, controlled gap.
TITLE_KICKER_FRAC = dict(cx=0.5, cy=0.044, w=0.50, h=0.044)
TITLE_HEADING_FRAC = dict(cx=0.512, cy=0.104, w=0.75, h=0.086)
TITLE_SUBTITLE_FRAC = dict(cx=0.5025, cy=0.140, w=0.60, h=0.040)

# --- two translucent corner illustrations flanking the title (type "decor"),
# like comparision.png's faint globe/plane (top-left) + resort/palms (top-right)
# and the hero's side decors. Pushed OUT to the corners (bleed off the left/right
# edges) so they fill the corner white space instead of floating inboard. ---
# tall in the top corners (full original height) but NARROWED on the inner side
# so they clear the column icons horizontally instead of shrinking vertically:
# left decor right-edge stops at col_left_icon's left (~x154 -> 0.10w), right
# decor left-edge stops at col_right_icon's right (~x1344 -> 0.875w).
SIDE_DECOR_LEFT_FRAC = dict(cx=0.045, cy=0.088, w=0.135, h=0.30)
SIDE_DECOR_RIGHT_FRAC = dict(cx=0.955, cy=0.132, w=0.190, h=0.32)

# --- column headers (fixed) ---
COL_LEFT_HEADER_FRAC = dict(cx=0.2935, cy=0.197, w=0.227, h=0.044)
COL_RIGHT_HEADER_FRAC = dict(cx=0.6995, cy=0.197, w=0.185, h=0.044)
COL_LEFT_ICON_FRAC = dict(cx=0.131, cy=0.188, w=0.062, h=0.092)
COL_RIGHT_ICON_FRAC = dict(cx=0.844, cy=0.188, w=0.062, h=0.092)

# --- VS divider icon (fixed position -- calibrated directly from the
# reference rather than derived from the row band; it sits level with the
# second row, not the band's geometric center) ---
VS_ICON_FRAC = dict(cx=0.500, cy=0.330, w=0.052, h=0.074)

# --- comparison rows (N per column, evenly spread down this fixed
# vertical band regardless of N) ---
ROW_Y_START = 0.2615
ROW_Y_END = 0.4655

LEFT_ICON_CX = 0.1615
LEFT_MARKER_CX = 0.129
LEFT_TEXT_X0 = 0.193
LEFT_ROW_W = 0.283

RIGHT_ICON_CX = 0.573
RIGHT_TEXT_X0 = 0.608
RIGHT_ROW_W = 0.283  # widened to match LEFT_ROW_W -- left edge (RIGHT_TEXT_X0)
                      # stays put, box just extends further right than before

ROW_ICON_FRAC = (0.040, 0.056)     # (w_frac_of_W, h_frac_of_H)
ROW_HEADING_H = 0.028
ROW_TEXT_H = 0.026
ROW_HEADING_Y_OFFSET = -0.010       # relative to the row's icon cy
ROW_TEXT_Y_OFFSET = +0.025          # nudged down from +0.018 -- heading and
                                     # text boxes were nearly touching
MARKER_D = 0.011

# --- KPI stat row (fixed at 3, icon left + number/label stacked to its
# right, evenly spread across this fixed span). number/label are both drawn
# centered (halign="center" in render_text_comparison.py), so they must share
# a common CENTER to actually line up on screen -- STAT_TEXT_CX_START/END is
# that shared center x, with the wider label box extending symmetrically
# past the narrower number box on both sides. ---
N_STATS = 3
STAT_ICON_X_START = 0.1565
STAT_ICON_X_END = 0.7025
STAT_TEXT_CX_START = 0.2445
STAT_TEXT_CX_END = 0.7785
STAT_ICON_CY = 0.579  # centered against the number+underline+label block's
                       # own visual span, not just stat_number's box (icon
                       # shares stat_number's top edge but is taller, so
                       # aligning icon-cy to number-cy left it looking
                       # top-heavy against the label sitting well below)
STAT_ICON_FRAC = (0.061, 0.090)
STAT_NUMBER_CY = 0.551
STAT_NUMBER_H = 0.058
# stat_label is rendered by draw_block() with valign="center", which centers
# purely on the box's CY midpoint and ignores box height entirely -- so
# STAT_LABEL_H below has NO effect on where the text actually lands (only on
# preview-bbox drawing). The underline in composite_comparison.py is drawn a
# fixed offset below stat_number's box bottom, independent of this box, so
# CY here just needs enough clearance below that underline for a 2-line
# label's rendered ink (~43px tall, centered on CY) not to collide with it,
# while leaving room above chart_title's box.
STAT_LABEL_CY = 0.614
STAT_LABEL_H = 0.042
STAT_NUMBER_W = 0.075
STAT_LABEL_W = 0.11
# Each stat's number/label sit a bit closer to its icon than looks right --
# nudge every stat's text column right to open up that gap. Icons untouched.
STAT_TEXT_CX_NUDGE = 0.008

# --- 3 fixed chart columns: index 0 is a "growth" before/after chart,
# indices 1-2 are bar charts (evenly spread across this fixed span). Height
# grew from 0.133 to 0.179 (+0.046) to absorb the space freed by dropping
# the title kicker above -- bottom edge (cy=0.7735, h/2=0.0895 -> 0.863)
# stays pinned exactly where it was, so the banner below is unaffected. ---
N_CHARTS = 3
CHART_X_START = 0.201
CHART_X_END = 0.777
CHART_TITLE_CY = 0.6615
CHART_TITLE_H = 0.032
CHART_TITLE_W = 0.27
# graph_0 (growth chart) keeps its own cx instead of chart_xs[0] -- its right
# edge stays put (0.326, unchanged from the old cx=0.201/w=0.25 box) while its
# left edge moves in by 0.03 (0.076 -> 0.106), narrowing it without touching
# chart_title_0's shared column center or chart_positions()'s interpolation
# (which the other two chart columns still depend on).
GRAPH_GROWTH_CX = 0.216
GRAPH_GROWTH_FRAC = dict(cy=0.7735, w=0.22, h=0.179)
GRAPH_BAR_FRAC = dict(cy=0.7735, w=0.21, h=0.179)

# --- optional: any chart slot (currently only ever the last bar chart, per
# fill_comparison_content.py's prompt) can be rendered as an icon + short
# fact sentence instead of a bar-chart image, when the model decides no
# fact cleanly supplies multiple comparable values for that slot. Icon sits
# at the left of the graph_k box, one text block fills the rest -- sized
# relative to that box's OWN fraction-space geometry (via
# chart_fact_sub_boxes() below) so it works for whichever chart index ends
# up using it, not just a hardcoded one. ---
CHART_FACT_ICON_CX_FRAC = 0.14
CHART_FACT_ICON_W_FRAC = 0.28
CHART_FACT_ICON_H_FRAC = 0.64
CHART_FACT_TEXT_CX_FRAC = 0.66
CHART_FACT_TEXT_W_FRAC = 0.62
CHART_FACT_TEXT_H_FRAC = 0.72

# --- closing banner (fixed). heading/text share a left edge that starts
# right after banner_icon's right edge (icon cx=0.253 + w/2=0.031 -> 0.284),
# not the icon's own center, so the icon and the text block never overlap. ---
# card_03 layout: the teal wave + compass fill the bottom-left corner, then a
# gold-ringed bell circle, then the left-aligned heading/text. Bell sits just
# right of the wave (~x0.234); heading/text start after the bell.
# bell circle center in the cropped banner_full.png asset (389/1536, 949/1024)
BANNER_ICON_FRAC = dict(cx=0.253, cy=0.927, w=0.048, h=0.072)
# circle/icon removed -> heading + text CENTER-aligned across the banner
BANNER_HEADING_FRAC = dict(cx=0.500, cy=0.907, w=0.60, h=0.052)
BANNER_TEXT_FRAC = dict(cx=0.500, cy=0.958, w=0.60, h=0.040)


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def chart_fact_sub_boxes(graph_box_2d: list[int]) -> dict[str, list[int]]:
    """icon/text sub-box_2d carved out of a graph_k box, for rendering that
    chart slot as an icon + short fact sentence instead of a chart image."""
    ymin, xmin, ymax, xmax = graph_box_2d
    x0, y0, x1, y1 = xmin / 1000, ymin / 1000, xmax / 1000, ymax / 1000
    bw, bh = x1 - x0, y1 - y0
    icon_cx = x0 + bw * CHART_FACT_ICON_CX_FRAC
    icon_cy = y0 + bh * 0.5
    text_cx = x0 + bw * CHART_FACT_TEXT_CX_FRAC
    text_w = bw * CHART_FACT_TEXT_W_FRAC
    return {
        "icon": _box_from_center(icon_cx, icon_cy, bw * CHART_FACT_ICON_W_FRAC, bh * CHART_FACT_ICON_H_FRAC),
        "text": _box_from_center(text_cx, y0 + bh * 0.5, text_w, bh * CHART_FACT_TEXT_H_FRAC),
    }


def row_positions(n: int) -> list[float]:
    """N evenly spaced y-fractions (row centers) across the fixed row band."""
    if n == 1:
        return [(ROW_Y_START + ROW_Y_END) / 2]
    step = (ROW_Y_END - ROW_Y_START) / (n - 1)
    return [ROW_Y_START + i * step for i in range(n)]


def _interp_positions(n: int, start: float, end: float) -> list[float]:
    if n == 1:
        return [(start + end) / 2]
    step = (end - start) / (n - 1)
    return [start + i * step for i in range(n)]


def stat_icon_positions(n: int = N_STATS) -> list[float]:
    return _interp_positions(n, STAT_ICON_X_START, STAT_ICON_X_END)


def stat_text_cx_positions(n: int = N_STATS) -> list[float]:
    xs = _interp_positions(n, STAT_TEXT_CX_START, STAT_TEXT_CX_END)
    if n == 3:
        xs = [x + STAT_TEXT_CX_NUDGE for x in xs]
    return xs


def chart_positions(n: int = N_CHARTS) -> list[float]:
    return _interp_positions(n, CHART_X_START, CHART_X_END)


def generate_comparison_layout(n_rows: int, n_stats: int = N_STATS, n_charts: int = N_CHARTS,
                                W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    boxes = []

    def add(role, box_type, cx, cy, w, h):
        boxes.append({
            "box_2d": _box_from_center(cx, cy, w, h),
            "label": "",
            "type": box_type,
            "role": role,
        })

    t = TITLE_KICKER_FRAC
    add("title_kicker", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_HEADING_FRAC
    add("title_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_SUBTITLE_FRAC
    add("title_subtitle", "text", t["cx"], t["cy"], t["w"], t["h"])
    d = SIDE_DECOR_LEFT_FRAC
    add("side_decor_left", "decor", d["cx"], d["cy"], d["w"], d["h"])
    d = SIDE_DECOR_RIGHT_FRAC
    add("side_decor_right", "decor", d["cx"], d["cy"], d["w"], d["h"])

    c = COL_LEFT_HEADER_FRAC
    add("col_left_header", "header", c["cx"], c["cy"], c["w"], c["h"])
    c = COL_LEFT_ICON_FRAC
    add("col_left_icon", "icon", c["cx"], c["cy"], c["w"], c["h"])
    c = COL_RIGHT_HEADER_FRAC
    add("col_right_header", "header", c["cx"], c["cy"], c["w"], c["h"])
    c = COL_RIGHT_ICON_FRAC
    add("col_right_icon", "icon", c["cx"], c["cy"], c["w"], c["h"])

    v = VS_ICON_FRAC
    add("vs_icon", "icon", v["cx"], v["cy"], v["w"], v["h"])

    icon_w, icon_h = ROW_ICON_FRAC
    for i, row_cy in enumerate(row_positions(n_rows)):
        add(f"left_row_icon_{i}", "icon", LEFT_ICON_CX, row_cy, icon_w, icon_h)
        add(f"left_row_marker_{i}", "marker", LEFT_MARKER_CX, row_cy, MARKER_D, MARKER_D)
        add(f"left_row_heading_{i}", "header", LEFT_TEXT_X0 + LEFT_ROW_W / 2,
            row_cy + ROW_HEADING_Y_OFFSET, LEFT_ROW_W, ROW_HEADING_H)
        add(f"left_row_text_{i}", "text", LEFT_TEXT_X0 + LEFT_ROW_W / 2,
            row_cy + ROW_TEXT_Y_OFFSET, LEFT_ROW_W, ROW_TEXT_H)

        add(f"right_row_icon_{i}", "icon", RIGHT_ICON_CX, row_cy, icon_w, icon_h)
        add(f"right_row_heading_{i}", "header", RIGHT_TEXT_X0 + RIGHT_ROW_W / 2,
            row_cy + ROW_HEADING_Y_OFFSET, RIGHT_ROW_W, ROW_HEADING_H)
        add(f"right_row_text_{i}", "text", RIGHT_TEXT_X0 + RIGHT_ROW_W / 2,
            row_cy + ROW_TEXT_Y_OFFSET, RIGHT_ROW_W, ROW_TEXT_H)

    icon_xs = stat_icon_positions(n_stats)
    text_cxs = stat_text_cx_positions(n_stats)
    for j in range(n_stats):
        add(f"stat_icon_{j}", "icon", icon_xs[j], STAT_ICON_CY, *STAT_ICON_FRAC)
        add(f"stat_number_{j}", "header", text_cxs[j], STAT_NUMBER_CY, STAT_NUMBER_W, STAT_NUMBER_H)
        add(f"stat_label_{j}", "text", text_cxs[j], STAT_LABEL_CY, STAT_LABEL_W, STAT_LABEL_H)

    chart_xs = chart_positions(n_charts)
    for k in range(n_charts):
        gx = GRAPH_GROWTH_CX if k == 0 else chart_xs[k]
        add(f"chart_title_{k}", "header", gx, CHART_TITLE_CY, CHART_TITLE_W, CHART_TITLE_H)
        g = GRAPH_GROWTH_FRAC if k == 0 else GRAPH_BAR_FRAC
        add(f"graph_{k}", "graph", gx, g["cy"], g["w"], g["h"])

    b = BANNER_ICON_FRAC
    add("banner_icon", "icon", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_HEADING_FRAC
    add("banner_heading", "header", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_TEXT_FRAC
    add("banner_text", "text", b["cx"], b["cy"], b["w"], b["h"])

    return boxes


def load_handplaced_reference(path: Path = None) -> list[dict]:
    """Load the real hand-placed card_03_boxes_er.json and tag with the same
    role scheme, for bbox-preview comparison. Schema has no `type` field, so
    it's derived from each label's prefix. "step:" entries are layout-only
    containers (never rendered) and "icon: Compass icon" is a decorative
    background flourish (not a generated content icon) -- both are dropped,
    matching how hub_geometry/timeline_geometry drop their own layout-only
    boxes."""
    import json
    path = path or (Path(__file__).parent / "card_03_boxes_er.json")
    raw = json.loads(path.read_text())

    kind_map = {"heading": "header", "subheading": "header", "text": "text",
                "icon": "icon", "graph": "graph"}

    role_map = {
        "heading: Behaviors vs. Brand Strategies": "title_heading",
        "subheading: Luxury Travel Trends": "title_kicker",
        "subheading: How luxury travelers and hotel brands shape the market": "title_subtitle",
        "subheading: Traveler Behaviors": "col_left_header",
        "subheading: Brand Strategies": "col_right_header",
        "icon: Traveler icon": "col_left_icon",
        "icon: Brand icon": "col_right_icon",
        "icon: VS icon": "vs_icon",
        "subheading: $427B": "stat_number_0",
        "subheading: 79%": "stat_number_1",
        "subheading: 62%": "stat_number_2",
        "text: 2028 luxury spend": "stat_label_0",
        "text: Jet-setters: friends/family inspiration": "stat_label_1",
        "text: Jet-setters: social media inspiration": "stat_label_2",
        "icon: Spend icon": "stat_icon_0",
        "icon: Friends/family icon": "stat_icon_1",
        "icon: Social media icon": "stat_icon_2",
        "subheading: Luxury Hospitality Spend Growth ($B)": "chart_title_0",
        "subheading: Hotel Brand Importance (%)": "chart_title_1",
        "subheading: Star Ranking Importance (%)": "chart_title_2",
        "graph: Luxury Hospitality Spend Growth graph": "graph_0",
        "graph: Hotel Brand Importance graph": "graph_1",
        "graph: Star Ranking Importance graph": "graph_2",
        "subheading: Personalization and Experience Drive Luxury Travel": "banner_heading",
        "text: Luxury travelers seek unique experiences and brands respond with tailored services.": "banner_text",
        "icon: Personalization bell icon": "banner_icon",
    }
    left_rows = [
        ("subheading: Younger Demographic", "text: Under 60s drive luxury spend", "icon: Younger demographic icon", "icon: Timeline node 1"),
        ("subheading: Frequent Travel", "text: Millennials/Gen Z: 5 trips avg. in 2023", "icon: Frequent travel icon", "icon: Timeline node 2"),
        ("subheading: Income Allocation", "text: Millennials/Gen Z: 29% income to travel", "icon: Income allocation icon", "icon: Timeline node 3"),
        ("subheading: Destination Priorities", "text: Gen Z: new places top; Gen X: eighth", "icon: Destination priorities icon", "icon: Timeline node 4"),
    ]
    right_rows = [
        ("subheading: Personalization", "text: Hotels track preferences, customize stays", "icon: Personalization icon"),
        ("subheading: Brand Importance", "text: 77% luxury travelers value hotel brands", "icon: Brand importance icon"),
        ("subheading: Star Ratings", "text: 84% luxury travelers value star rankings", "icon: Star ratings icon"),
        ("subheading: Digital Detox", "text: Luxury travelers: 2-3x likelier to disconnect", "icon: Digital detox icon"),
    ]
    for i, (sub_l, text_l, icon_l, marker_l) in enumerate(left_rows):
        role_map[sub_l] = f"left_row_heading_{i}"
        role_map[text_l] = f"left_row_text_{i}"
        role_map[icon_l] = f"left_row_icon_{i}"
        role_map[marker_l] = f"left_row_marker_{i}"
    for i, (sub_l, text_l, icon_l) in enumerate(right_rows):
        role_map[sub_l] = f"right_row_heading_{i}"
        role_map[text_l] = f"right_row_text_{i}"
        role_map[icon_l] = f"right_row_icon_{i}"

    out = []
    for d in raw:
        kind, content = d["label"].split(":", 1)
        kind = kind.strip().lower()
        if kind == "step" or d["label"] == "icon: Compass icon":
            continue
        role = role_map[d["label"]]
        box_type = "marker" if role.startswith("left_row_marker_") else kind_map[kind]
        out.append({"box_2d": d["box_2d"], "label": d["label"], "type": box_type, "role": role})
    return out


if __name__ == "__main__":
    for n in (3, 4, 5, 6):
        layout = generate_comparison_layout(n)
        expected = 3 + 2 + 4 + 1 + 7 * n + 3 * N_STATS + 2 * N_CHARTS + 3
        assert len(layout) == expected, f"n={n}: got {len(layout)}, expected {expected}"
        for b in layout:
            ymin, xmin, ymax, xmax = b["box_2d"]
            assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, (n, b)
        print(f"n={n}: {len(layout)} boxes OK")

    ref = load_handplaced_reference()
    print(f"hand-placed reference: {len(ref)} boxes")
