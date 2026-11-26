"""Parametric hub box geometry -- "central glowing orb + two spoke columns +
KPI stat row + closing banner" layout (rebuilt to match the reference
`How Transparency is Transforming Business Operations` design).

Given N (spoke count) and a canvas size, computes box_2d/type/role entries for:

  * title band          -- title_subheading (kicker), title_heading,
                           title_subtitle
  * central hub orb     -- hub_icon + hub_text, centered
  * N spokes            -- laid out in TWO vertical columns flanking the orb
                           (ceil(N/2) on the left, floor(N/2) on the right),
                           each spoke = one circular icon badge (on the INNER
                           side, toward the orb) + a subheading + a supporting
                           text block (on the OUTER side)
  * 5 KPI stat callouts -- a bottom row of stat_icon/stat_number/stat_label
                           triples (like the timeline template's stat row)
  * closing banner      -- closing_icon (drawn as symmetric bookends by the
                           compositor) + closing_subheading + closing_text

box_2d values are permille [ymin,xmin,ymax,xmax]. `label` is left "" -- filled
later by fill_hub_content.fill_hub_content(). `role` uniquely identifies each
box for downstream steps (content-fill/icon-gen/compositing/text), independent
of label text.

Spoke count is parametric in N_RANGE (5..8): a column with m spokes spreads
its m rows evenly down the spoke band, so odd counts (e.g. 3+2 for N=5) still
balance around the orb.
"""
import math
from pathlib import Path

DEFAULT_W, DEFAULT_H = 1536, 1024  # matches backgrounds/gptimage_variants/colors size

N_STATS = 5   # fixed KPI stat-callout count (bottom row), like the timeline template

# --- title band (top, fixed regardless of N) ---
# cy's kept close together so the kicker/heading/subtitle read as one tight
# title block (the boxes are taller than their ink, so large cy gaps leave a
# lot of air between the lines).
TITLE_SUBHEADING_FRAC = dict(cx=0.500, cy=0.036, w=0.46, h=0.032)   # kicker/eyebrow
TITLE_HEADING_FRAC    = dict(cx=0.500, cy=0.084, w=0.94, h=0.082)
TITLE_SUBTITLE_FRAC   = dict(cx=0.500, cy=0.128, w=0.66, h=0.034)

# --- two translucent corner illustrations flanking the title (type "decor"),
# like the comparison/hero templates: pasted BACKMOST with an organic vignette
# so they fade softly into the card. They bleed off the top corners. ---
SIDE_DECOR_LEFT_FRAC  = dict(cx=0.052, cy=0.120, w=0.150, h=0.230)
SIDE_DECOR_RIGHT_FRAC = dict(cx=0.948, cy=0.120, w=0.150, h=0.230)

# --- central hub (a single big schnell-rendered icon, no orb) ---
HUB_CENTER_FRAC = (0.500, 0.405)            # icon center + connector origin (cx,cy frac)
HUB_ICON_RENDER_FRAC_W = 0.150              # big central icon: rendered DIAMETER, frac_of_W
HUB_ICON_FRAC = dict(w=0.150, h=0.160)      # nominal box (actual render size set in compositor)
HUB_TEXT_FRAC = dict(w=0.210, h=0.048)      # hub label box (sits BELOW the big icon)
HUB_ICON_DY = -0.018                        # icon center offset from hub center, frac_of_H
HUB_TEXT_DY = +0.155                        # label sits clear BELOW the big icon (not on it)

# --- spokes ---
# Icon badges lie on an ARC (ellipse) around the hub on each side, while each
# spoke's text block stays in a fixed OUTER column. Middle rows push the badge
# furthest out (widest point of the arc); top/bottom rows curve it back toward
# center -- matching the reference's fanned, curved spoke arrangement.
SPOKE_ROW_TOP_FRAC = 0.216                  # y-center of the top spoke row
SPOKE_ROW_BOT_FRAC = 0.600                  # y-center of the bottom spoke row
ICON_ARC_RX = 0.180                         # arc horizontal radius, frac_of_W
ICON_ARC_RY = 0.280                         # arc vertical radius, frac_of_H (>= row half-span)
SPOKE_TEXT_GAP = 0.150                      # text-block center offset OUTWARD from its badge
                                            # (so the text follows the same arc as the badges)
BADGE_FRAC = dict(w=0.092, h=0.107)         # spoke icon box (no ring; the min(w*W,h*H) sets
                                            # the icon size -- h binds, so keep it generous)
SPOKE_SUB_FRAC  = dict(w=0.200, h=0.050)    # spoke subheading box (2-line)
SPOKE_TEXT_FRAC = dict(w=0.200, h=0.052)    # spoke supporting-text box (2-line)
SPOKE_SUB_DY  = -0.026                      # subheading center offset from row center
SPOKE_TEXT_DY = +0.020                      # text center offset from row center (tighter to heading)

# --- KPI stat row (fixed at 5) ---
STAT_ROW_CY = 0.738
STAT_PITCH = 0.190                          # horizontal spacing between stat-cell centers
STAT_BADGE_FRAC  = dict(w=0.050, h=0.070)   # circular stat badge (left of each cell)
STAT_NUMBER_FRAC = dict(w=0.100, h=0.050)   # big number (right of badge)
STAT_LABEL_FRAC  = dict(w=0.116, h=0.050)   # 2-line label (under the number)
STAT_BADGE_DX  = -0.056                     # badge center offset from cell center
STAT_TEXT_DX   = +0.030                     # number/label center offset from cell center
STAT_NUMBER_DY = -0.022
STAT_LABEL_DY  = +0.028

# --- closing banner (bottom, fixed) ---
CLOSING_SUBHEADING_FRAC = dict(cx=0.500, cy=0.872, w=0.60, h=0.055)
CLOSING_TEXT_FRAC       = dict(cx=0.500, cy=0.928, w=0.66, h=0.040)
CLOSING_ICON_FRAC       = dict(cx=0.145, cy=0.898, w=0.050, h=0.090)  # left bookend; mirrored right by compositor


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    """-> box_2d permille [ymin,xmin,ymax,xmax], clamped to [1,999]."""
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def _split_columns(n: int) -> tuple[int, int]:
    """(left_count, right_count): left takes the extra one on odd counts."""
    left = math.ceil(n / 2)
    return left, n - left


def _row_ys(m: int, m_ref: int | None = None) -> list[float]:
    """m evenly-spread row y-centers across the spoke band (single row -> mid).

    When m_ref (the OTHER column's row count) is given and larger, the m rows
    use THAT column's row PITCH and are centered in the band, instead of being
    stretched to span the full band themselves. Otherwise a 2-spoke side puts
    its two badges at the band's extreme top and bottom while the 3-spoke side
    sits tightly packed -- an uneven, oversized gap on the short side (the
    "weird gap"). Sharing the pitch makes both columns' spacing uniform."""
    if m <= 0:
        return []
    if m == 1:
        return [(SPOKE_ROW_TOP_FRAC + SPOKE_ROW_BOT_FRAC) / 2]
    ref = m if m_ref is None else max(m, m_ref)
    band = SPOKE_ROW_BOT_FRAC - SPOKE_ROW_TOP_FRAC
    pitch = band / (ref - 1)
    start = SPOKE_ROW_TOP_FRAC + (band - pitch * (m - 1)) / 2   # center m rows
    return [start + i * pitch for i in range(m)]


def spoke_side(i: int, n: int) -> str:
    """Which column spoke i lands in: 'left' for the first ceil(n/2), else 'right'."""
    left, _ = _split_columns(n)
    return "left" if i < left else "right"


def _arc_badge_cx(side: str, row_cy: float) -> float:
    """x-center of a spoke's icon badge, placed on an ellipse arc around the
    hub: furthest from center at the arc's mid-height, curving back in toward
    the top/bottom rows."""
    hub_cx, hub_cy = HUB_CENTER_FRAC
    dy = row_cy - hub_cy
    f = math.sqrt(max(0.0, 1.0 - (dy / ICON_ARC_RY) ** 2))
    off = ICON_ARC_RX * f
    return hub_cx - off if side == "left" else hub_cx + off


def generate_hub_layout(n_spokes: int, W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    """Returns box_2d/label/type/role dicts for the full redesigned hub card:
    title (kicker/heading/subtitle), central orb (icon+text), n_spokes spoke
    triples in two columns, 5 KPI stat triples, and a closing-banner triple."""
    boxes = []

    def add(role, box_type, cx, cy, w, h):
        boxes.append({
            "box_2d": _box_from_center(cx, cy, w, h),
            "label": "",
            "type": box_type,
            "role": role,
        })

    # --- title band ---
    t = TITLE_SUBHEADING_FRAC
    add("title_subheading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_HEADING_FRAC
    add("title_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_SUBTITLE_FRAC
    add("title_subtitle", "text", t["cx"], t["cy"], t["w"], t["h"])

    # --- two translucent corner illustrations (type "decor") ---
    d = SIDE_DECOR_LEFT_FRAC
    add("side_decor_left", "decor", d["cx"], d["cy"], d["w"], d["h"])
    d = SIDE_DECOR_RIGHT_FRAC
    add("side_decor_right", "decor", d["cx"], d["cy"], d["w"], d["h"])

    # --- central orb ---
    hub_cx, hub_cy = HUB_CENTER_FRAC
    add("hub_icon", "icon", hub_cx, hub_cy + HUB_ICON_DY, HUB_ICON_FRAC["w"], HUB_ICON_FRAC["h"])
    add("hub_text", "header", hub_cx, hub_cy + HUB_TEXT_DY, HUB_TEXT_FRAC["w"], HUB_TEXT_FRAC["h"])

    # --- spokes: two arcs ---
    left_n, right_n = _split_columns(n_spokes)
    # both columns share the taller column's row pitch, so the shorter side's
    # badges stay uniformly spaced + centered instead of stretching to the band edges
    m_ref = max(left_n, right_n)
    left_ys, right_ys = _row_ys(left_n, m_ref), _row_ys(right_n, m_ref)
    for i in range(n_spokes):
        if i < left_n:
            row_cy, side = left_ys[i], "left"
        else:
            row_cy, side = right_ys[i - left_n], "right"
        badge_cx = _arc_badge_cx(side, row_cy)
        # text block sits a fixed distance OUTWARD from its badge, so it
        # follows the same arc (middle rows push out, top/bottom curve in).
        text_cx = badge_cx - SPOKE_TEXT_GAP if side == "left" else badge_cx + SPOKE_TEXT_GAP
        add(f"spoke_icon_{i}", "icon", badge_cx, row_cy, BADGE_FRAC["w"], BADGE_FRAC["h"])
        add(f"spoke_subheading_{i}", "header", text_cx, row_cy + SPOKE_SUB_DY,
            SPOKE_SUB_FRAC["w"], SPOKE_SUB_FRAC["h"])
        add(f"spoke_text_{i}", "text", text_cx, row_cy + SPOKE_TEXT_DY,
            SPOKE_TEXT_FRAC["w"], SPOKE_TEXT_FRAC["h"])

    # --- KPI stat row (5) ---
    start_cx = 0.5 - (N_STATS - 1) / 2 * STAT_PITCH
    for i in range(N_STATS):
        cell_cx = start_cx + i * STAT_PITCH
        add(f"stat_icon_{i}", "icon", cell_cx + STAT_BADGE_DX, STAT_ROW_CY,
            STAT_BADGE_FRAC["w"], STAT_BADGE_FRAC["h"])
        add(f"stat_number_{i}", "header", cell_cx + STAT_TEXT_DX, STAT_ROW_CY + STAT_NUMBER_DY,
            STAT_NUMBER_FRAC["w"], STAT_NUMBER_FRAC["h"])
        add(f"stat_label_{i}", "text", cell_cx + STAT_TEXT_DX, STAT_ROW_CY + STAT_LABEL_DY,
            STAT_LABEL_FRAC["w"], STAT_LABEL_FRAC["h"])

    # --- closing banner ---
    c = CLOSING_ICON_FRAC
    add("closing_icon", "icon", c["cx"], c["cy"], c["w"], c["h"])
    c = CLOSING_SUBHEADING_FRAC
    add("closing_subheading", "header", c["cx"], c["cy"], c["w"], c["h"])
    c = CLOSING_TEXT_FRAC
    add("closing_text", "text", c["cx"], c["cy"], c["w"], c["h"])

    return boxes


def load_handplaced_reference(path: Path = None) -> list[dict]:
    """Load the legacy hand-placed 7-spoke radial template
    (schnell/card_04_boxes_er-2.json) tagged with the old role scheme, for
    bbox-preview diffing against the historical layout. Retained for
    preview_hub_bboxes.py; NOT used by the redesigned pipeline."""
    import json
    path = path or (Path(__file__).parent / "card_04_boxes_er-2.json")
    raw = json.loads(path.read_text())
    by_label = {d["label"]: d for d in raw}

    role_map = {
        "heading: Training and Leadership": "title_heading",
        "subheading: Hilton's People": "title_subheading",
        "icon: Hilton H logo": "hub_icon",
        "text: Hilton LEADERSHIP": "hub_text",
        "subheading: Leadership Grows Through Autonomy and Global Experience": "closing_subheading",
        "text: Hilton's culture enables career progression and resilience in its people.": "closing_text",
        "icon: globe icon": "closing_icon",
    }
    spokes = [
        ("icon: compass icon", "subheading: Autonomy Culture", "text: Team members choose how to achieve goals"),
        ("icon: ladder icon", "subheading: Silcock's Journey", "text: Banquet waiter to corporate leader"),
        ("icon: upward growth arrow icon", "subheading: Vaughan's Progression", "text: Night auditor to SVP & brand launches"),
        ("icon: globe with airplane icon", "subheading: International Training", "text: Global experience in leadership roles"),
        ("icon: shield with heart icon", "subheading: Crisis Commitment", "text: Stayed open during Japan & Sri Lanka disasters"),
        ("icon: storefront icon", "subheading: Conrad Hilton Roots", "text: Entrepreneurial spirit from early work"),
        ("icon: magnifying glass icon", "subheading: The Hilton Effect", "text: External study of Hilton's impact"),
    ]
    for i, (icon_l, sub_l, text_l) in enumerate(spokes):
        role_map[icon_l] = f"spoke_icon_{i}"
        role_map[sub_l] = f"spoke_subheading_{i}"
        role_map[text_l] = f"spoke_text_{i}"

    out = []
    for label, role in role_map.items():
        d = by_label[label]
        out.append({"box_2d": d["box_2d"], "label": d["label"], "type": d["type"], "role": role})
    return out


if __name__ == "__main__":
    for n in (5, 6, 7, 8):
        layout = generate_hub_layout(n)
        # title(3) + decor(2) + orb(2) + spokes(3N) + stats(3*5) + closing(3)
        expected = 3 + 2 + 2 + 3 * n + 3 * N_STATS + 3
        assert len(layout) == expected, f"n={n}: got {len(layout)} boxes, expected {expected}"
        for b in layout:
            ymin, xmin, ymax, xmax = b["box_2d"]
            assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, (n, b)
        roles = {b["role"] for b in layout}
        assert len({r for r in roles if r.startswith("spoke_icon_")}) == n
        print(f"n={n}: {len(layout)} boxes OK")
