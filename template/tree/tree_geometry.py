"""Parametric geometry for the "branching milestone timeline" archetype: a
numbered corner badge + title block, a horizontal timeline with N primary
milestones (icon above the line, small dot marker on the line, colored
title + detail below), each milestone branching down via an elbow
connector into a variable number of child items (icon + subheading + text),
and a fixed solid-band closing banner (icon + heading + text) at the bottom.

Calibrated from card_05.png (Hilton's Employee Development & Innovations) via
Gemini Robotics-ER 1.6 grounding -- see card_05_boxes_raw.json (raw
detections) and card_05_overlay.png (QA: detections drawn on the real card).
box_2d values below are that grounding's own [ymin,xmin,ymax,xmax] permille
output, used directly per-axis (Robotics-ER already normalizes x to image
width and y to image height independently, matching this codebase's box_2d
convention, so no extra conversion is needed regardless of DEFAULT_W/H).

Mirrors timeline_geometry.py's approach: box_2d permille
[ymin,xmin,ymax,xmax], `type` for the text renderer (header/text/icon), a
"marker" type for elements the compositor draws directly rather than the
generic renderer/icon-gen touching them (the plain dot markers, the banner
background band, and the numbered corner badge -- composite_tree.py draws
that badge's navy square + numeral itself, the same way composite_timeline.py
draws its card_number chip), and a stable `role` field independent of label
text. Unlike timeline_geometry (fixed step count driving fixed-count KPI
stats), each milestone here can have a different number of children -- so
generate_tree_layout takes an explicit `children_counts` list (one entry per
step) rather than a single N, since the branch structure is authored
content, not a layout parameter.

Supported variant space: 2 or 3 top-layer nodes (steps), each with 2 or 3
children -- i.e. children_counts is a length-2-or-3 list of 2s and 3s. The
geometry is verified overlap-free across all 12 of those combinations (see
__main__); it will still produce boxes outside that range, but larger N /
child counts aren't a tuned target.

Every child role is double-indexed as `child_<field>_<step>_<child>` so
composite_tree.py can group a step's children for its elbow connector, and
color them to match their parent step -- unlike spoke_palette.color_for_role
(which keys off the LAST `_N`), tree roles must key off the FIRST index (the
step), see composite_tree.py/render_text_tree.py's own `_branch_color()`.
"""
from pathlib import Path

DEFAULT_W, DEFAULT_H = 1536, 1024

# --- corner badge + title block (fixed) -- real box_2d from card_05_boxes_raw.json:
#   icon: 05                                       [28,21,112,79]
#   heading: Hilton's Employee...                   [60,98,120,839]
#   subheading: PEOPLE, PROCESS, AND PRODUCT        [33,98,52,333]
#   subheading: A legacy of operational firsts...   [131,98,156,420]
# kicker/heading/subtitle share the real left edge (x=98/1000=0.098); widths
# below are grown past the reference's own (short-text) widths to give
# longer generated copy room, left edge held fixed so the column still reads
# as one left-aligned block.
TITLE_BADGE_FRAC = dict(cx=0.050, cy=0.070, w=0.058, h=0.084)
TITLE_KICKER_FRAC = dict(cx=0.373, cy=0.0425, w=0.55, h=0.032)
TITLE_HEADING_FRAC = dict(cx=0.473, cy=0.090, w=0.75, h=0.075)
TITLE_SUBTITLE_FRAC = dict(cx=0.348, cy=0.1435, w=0.50, h=0.035)

# --- timeline row (N steps evenly spread across this x-range) -- the real
#     card_05 step icon centers (Heat-Avoiding/Room Service/In-Room TV) were
#     0.195/0.462/0.733, i.e. left-shifted (midpoint 0.464, not 0.5) so the
#     right margin ran wider than the left. We re-center the span about 0.5
#     and widen it slightly, so the outermost steps' outer margins match and
#     there's a bit more room between parents. (The real timeline line was
#     already centered, 0.139-0.861; composite_tree.py draws the line span
#     from the step centers + a margin, so centering the steps centers it.) ---
TIMELINE_X_START = 0.205
TIMELINE_X_END = 0.795
TIMELINE_LINE_CY = 0.348
TIMELINE_LINE_X_START = 0.139
TIMELINE_LINE_X_END = 0.861
STEP_ICON_CY = 0.2525
STEP_ICON_FRAC = (0.100, 0.155)
STEP_MARKER_D = 0.014
STEP_TITLE_CY = 0.379
STEP_TITLE_H = 0.045
STEP_TEXT_CY = 0.4205
STEP_TEXT_H = 0.060
STEP_COL_W = 0.20          # width of a step's own title/detail box (real max ~0.189)

# --- 2-node variant: with only two parents the default span leaves a large
#     empty middle. Pull the parents to a symmetric, moderately-spread pair
#     (equal left/right margins by construction) and give both the steps and
#     their children wider boxes + a wider child spread to fill the freed
#     horizontal room. n>=3 keeps the values above unchanged. ---
TWO_NODE_STEP_CX = (0.29, 0.71)
TWO_NODE_STEP_COL_W = 0.32
TWO_NODE_CHILD_GAP = 0.20
TWO_NODE_CHILD_COL_W = 0.165
TWO_NODE_CHILD_BAND_CAP_RATIO = 0.60

# --- children (variable count per step, spread within that step's own
#     column band so neighboring steps' children never collide) -- real
#     gaps between adjacent children: ~0.14 at k=2 (Energy Savings/Autonomy,
#     Int'l Training/Career Progression), ~0.114 at k=3 (Hilton Honors/
#     Crisis/Free Breakfast) -- i.e. the gap itself compresses a bit as k
#     grows, which CHILD_BAND_CAP_RATIO's spacing-relative cap reproduces. ---
CHILD_GAP = 0.145          # x-distance between adjacent children in one step
CHILD_BAND_CAP_RATIO = 0.62  # band width never exceeds step spacing * this,
                              # so neighboring steps' bands can't touch
# Per-child column width cap. Raised well above the real ~0.09 so it is NOT
# the binding constraint -- instead the child box grows to fill whatever room
# its own node's territory leaves (the `room`/`sibling_gap`/`gap*ratio` mins
# in generate_tree_layout do the real capping). The effect: a node with only
# 2 children gets noticeably WIDER subheading/text boxes than a 3-child node
# in the same 3-parent card, since 2 children leave more horizontal room.
CHILD_COL_W_DEFAULT = 0.14
CHILD_COL_W_RATIO = 0.95
CHILD_ICON_CY = 0.5715
CHILD_ICON_FRAC = (0.065, 0.107)
CHILD_SUBHEAD_CY = 0.661
CHILD_SUBHEAD_H = 0.054
CHILD_TEXT_CY = 0.720
CHILD_TEXT_H = 0.078

# --- closing banner (fixed, solid band regardless of N) -- real: icon
#     [811,42,944,156], heading [818,185,869,735], text [881,187,945,570] --
#     heading/text share left edge x=~0.186; widths grown for longer copy. ---
BANNER_BG_FRAC = dict(cx=0.5, cy=0.878, w=0.97, h=0.22)
BANNER_ICON_FRAC = dict(cx=0.099, cy=0.8775, w=0.114, h=0.133)
BANNER_HEADING_FRAC = dict(cx=0.485, cy=0.8435, w=0.60, h=0.06)
BANNER_TEXT_FRAC = dict(cx=0.486, cy=0.918, w=0.60, h=0.09)


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def step_positions(n: int) -> list[float]:
    """N evenly spaced x-fractions across the timeline's fixed span."""
    if n == 1:
        return [(TIMELINE_X_START + TIMELINE_X_END) / 2]
    step = (TIMELINE_X_END - TIMELINE_X_START) / (n - 1)
    return [TIMELINE_X_START + i * step for i in range(n)]


def step_spacing(n: int) -> float:
    if n <= 1:
        return TIMELINE_X_END - TIMELINE_X_START
    return (TIMELINE_X_END - TIMELINE_X_START) / (n - 1)


_MARGIN = 0.045


def child_positions(step_cx: float, band_w: float, k: int) -> list[float]:
    """k evenly spaced x-fractions within [step_cx - band_w/2, step_cx + band_w/2],
    clamped inward so the outermost steps' children never run off-canvas."""
    if k == 1:
        return [step_cx]
    lo, hi = step_cx - band_w / 2, step_cx + band_w / 2
    lo, hi = max(lo, _MARGIN), min(hi, 1 - _MARGIN)
    step = (hi - lo) / (k - 1)
    return [lo + i * step for i in range(k)]


def generate_tree_layout(children_counts: list[int],
                          W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    """`children_counts`: one entry per milestone step, e.g. [2, 2, 3] to
    match card_05.png's reference structure (3 steps, 2/2/3 children)."""
    n_steps = len(children_counts)
    boxes = []

    def add(role, box_type, cx, cy, w, h):
        boxes.append({
            "box_2d": _box_from_center(cx, cy, w, h),
            "label": "",
            "type": box_type,
            "role": role,
        })

    t = TITLE_BADGE_FRAC
    # "marker" (not "header"): composite_tree.py draws this badge's navy
    # square + card-id numeral directly, the same way composite_timeline.py
    # draws its card_number chip -- it isn't LLM-authored copy, so it must
    # stay out of render_text_tree's generic header pool and out of icon-gen.
    add("title_badge", "marker", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_KICKER_FRAC
    add("title_kicker", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_HEADING_FRAC
    add("title_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_SUBTITLE_FRAC
    add("title_subtitle", "text", t["cx"], t["cy"], t["w"], t["h"])

    icon_w, icon_h = STEP_ICON_FRAC
    # 2-node gets its own inward-pulled, symmetric parents + wider treatment
    # (see TWO_NODE_* constants); n>=3 uses the centered timeline span.
    if n_steps == 2:
        step_cxs = list(TWO_NODE_STEP_CX)
        gap, col_cap, band_cap_ratio = TWO_NODE_CHILD_GAP, TWO_NODE_CHILD_COL_W, TWO_NODE_CHILD_BAND_CAP_RATIO
        step_col_w = TWO_NODE_STEP_COL_W
    else:
        step_cxs = step_positions(n_steps)
        gap, col_cap, band_cap_ratio = CHILD_GAP, CHILD_COL_W_DEFAULT, CHILD_BAND_CAP_RATIO
        # both step columns and child bands must additionally respect the
        # actual step-to-step spacing (not just their own fixed caps), or
        # dense-N configs overlap their neighbor -- mirrors hero/comparison's
        # column_width() pattern of capping at a ratio of the real spacing.
        step_col_w = min(STEP_COL_W, step_spacing(n_steps) * 0.9)
    spacing = (step_cxs[1] - step_cxs[0]) if n_steps > 1 else (TIMELINE_X_END - TIMELINE_X_START)

    for i, cx in enumerate(step_cxs):
        add(f"step_icon_{i}", "icon", cx, STEP_ICON_CY, icon_w, icon_h)
        add(f"step_marker_{i}", "marker", cx, TIMELINE_LINE_CY, STEP_MARKER_D, STEP_MARKER_D)
        add(f"step_title_{i}", "header", cx, STEP_TITLE_CY, step_col_w, STEP_TITLE_H)
        add(f"step_text_{i}", "text", cx, STEP_TEXT_CY, step_col_w, STEP_TEXT_H)

        k = children_counts[i]
        band_w = min((k - 1) * gap, spacing * band_cap_ratio) if k > 1 else 0.0
        # cap child column width three ways: its own default/gap-ratio caps,
        # the room left between this step's band and the next step's (else a
        # wide band / tight N lets neighboring steps' children touch), and
        # the actual gap BETWEEN this step's own siblings (else a band
        # packs its own children too tight for their column width, colliding
        # with each other instead)
        room = max(0.03, (spacing - band_w) * 0.85)
        sibling_gap = (band_w / (k - 1)) * 0.9 if k > 1 else 1.0
        child_w = min(col_cap, gap * CHILD_COL_W_RATIO, room, sibling_gap)
        # the icon itself is a fixed size (CHILD_ICON_FRAC) independent of
        # child_w -- also shrink it (preserving aspect) when siblings are
        # packed tighter than the icon is wide, same dense-N edge case
        icon_cw, icon_ch = CHILD_ICON_FRAC
        icon_cap = min(sibling_gap, room)
        if icon_cw > icon_cap:
            icon_ch *= icon_cap / icon_cw
            icon_cw = icon_cap
        for j, ccx in enumerate(child_positions(cx, band_w, k)):
            add(f"child_icon_{i}_{j}", "icon", ccx, CHILD_ICON_CY, icon_cw, icon_ch)
            add(f"child_subheading_{i}_{j}", "header", ccx, CHILD_SUBHEAD_CY, child_w, CHILD_SUBHEAD_H)
            add(f"child_text_{i}_{j}", "text", ccx, CHILD_TEXT_CY, child_w, CHILD_TEXT_H)

    b = BANNER_BG_FRAC
    add("banner_bg", "marker", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_ICON_FRAC
    add("banner_icon", "icon", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_HEADING_FRAC
    add("banner_heading", "header", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_TEXT_FRAC
    add("banner_text", "text", b["cx"], b["cy"], b["w"], b["h"])

    return boxes


def load_handplaced_reference(path: Path = None) -> list[dict]:
    """Load the real Robotics-ER-grounded card_05_boxes_raw.json and tag with
    the same role scheme, for apples-to-apples bbox-preview comparison
    against generate_tree_layout([2, 2, 3])'s output. Raw labels are
    "<category>: <content>"; category is mapped to this template's `type`,
    and each label's content is matched to its role by hand (fixed set,
    since this is one specific reference card, not a parametric loader)."""
    import json
    path = path or (Path(__file__).parent / "card_05_boxes_raw.json")
    raw = json.loads(path.read_text())
    by_label = {d["label"]: d for d in raw}

    kind_map = {"heading": "header", "subheading": "header", "text": "text",
                "icon": "icon", "graph": "marker"}

    role_map = {
        "icon: 05": "title_badge",
        "subheading: PEOPLE, PROCESS, AND PRODUCT": "title_kicker",
        "heading: Hilton's Employee Development & Innovations": "title_heading",
        "subheading: A legacy of operational firsts and career growth": "title_subtitle",
        "graph: timeline arrow": "step_marker_0",  # stand-in: whole line, not just one marker
        "icon: Hilton logo": "banner_icon",
        "subheading: Innovation Drives People and Experience": "banner_heading",
        "text: Hilton's operational firsts and people-focused culture "
        "fuel industry leadership and guest satisfaction.": "banner_text",
    }
    steps = [
        ("icon: Heat-Avoiding Design icon", "subheading: 1925: Heat-Avoiding Design",
         "text: First hotel with no rooms facing west"),
        ("icon: Room Service Debut icon", "subheading: 1930: Room Service Debut",
         "text: Room service introduced at Waldorf Astoria"),
        ("icon: In-Room Television First icon", "subheading: 1947: In-Room Television First",
         "text: First hotel to install guest room TVs"),
    ]
    for i, (icon_l, sub_l, text_l) in enumerate(steps):
        role_map[icon_l] = f"step_icon_{i}"
        role_map[sub_l] = f"step_title_{i}"
        role_map[text_l] = f"step_text_{i}"

    children_by_step = [
        [("icon: Energy Savings Leadership icon", "subheading: Energy Savings Leadership",
          "text: Mo Khan cut $100,000/month in electric bills"),
         ("icon: Autonomy Culture icon", "subheading: Autonomy Culture",
          "text: Team flexibility in meeting goals")],
        [("icon: International Training Roles icon", "subheading: International Training Roles",
          "text: Training on reservation and pricing systems"),
         ("icon: Career Progression Stories icon", "subheading: Career Progression Stories",
          "text: Vaughan: night auditor to SVP; Jacques D'Rovencourt: assistant manager to GM")],
        [("icon: Hilton Honors App icon", "subheading: Hilton Honors App",
          "text: Book, select rooms, Digital Key, check out"),
         ("icon: Crisis Commitment icon", "subheading: Crisis Commitment",
          "text: Team resilience in Japan and Colombo"),
         ("icon: Free Breakfast at Hampton icon", "subheading: Free Breakfast at Hampton",
          "text: 90%+ guests use free breakfast")],
    ]
    for i, children in enumerate(children_by_step):
        for j, (icon_l, sub_l, text_l) in enumerate(children):
            role_map[icon_l] = f"child_icon_{i}_{j}"
            role_map[sub_l] = f"child_subheading_{i}_{j}"
            role_map[text_l] = f"child_text_{i}_{j}"

    out = []
    for label, role in role_map.items():
        d = by_label[label]
        cat = label.split(":", 1)[0].strip().lower()
        box_type = "marker" if role in ("step_marker_0", "title_badge") else kind_map[cat]
        out.append({"box_2d": d["box_2d"], "label": d["label"], "type": box_type, "role": role})
    return out


def _overlaps(counts: list[int]) -> list[tuple[str, str]]:
    """Same-row (icon/subheading/text) x-overlap check across step + child
    boxes, so the supported variant space can be asserted collision-free."""
    boxes = generate_tree_layout(counts)
    by_role = {b["role"]: b for b in boxes}
    roles = [r for r in by_role if r.startswith(("step_", "child_"))]

    def group(r):
        return r.rsplit("_", 2)[0] if r.startswith("child_") else r.rsplit("_", 1)[0]

    bad = []
    for i, r1 in enumerate(roles):
        for r2 in roles[i + 1:]:
            if group(r1) != group(r2):
                continue
            y1a, x1a, y2a, x2a = by_role[r1]["box_2d"]
            y1b, x1b, y2b, x2b = by_role[r2]["box_2d"]
            if x1a < x2b and x1b < x2a and y1a < y2b and y1b < y2a:
                bad.append((r1, r2))
    return bad


if __name__ == "__main__":
    import itertools

    # the full supported variant space: 2 or 3 top nodes, each 2 or 3 children
    configs = []
    for n_top in (2, 3):
        configs += [list(c) for c in itertools.product((2, 3), repeat=n_top)]

    for counts in configs:
        layout = generate_tree_layout(counts)
        expected = 4 + 4 * len(counts) + 3 * sum(counts) + 4
        assert len(layout) == expected, f"{counts}: got {len(layout)}, expected {expected}"
        for b in layout:
            ymin, xmin, ymax, xmax = b["box_2d"]
            assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, (counts, b)
        bad = _overlaps(counts)
        assert not bad, f"{counts}: overlaps {bad}"
        print(f"children_counts={counts}: {len(layout)} boxes, no overlaps OK")

    ref = load_handplaced_reference()
    print(f"hand-placed reference: {len(ref)} boxes")
    assert len(ref) == 8 + 3 * 3 + 3 * 7, f"expected 34, got {len(ref)}"
