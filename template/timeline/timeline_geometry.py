"""Parametric geometry for the "timeline + KPI stats + chart + banner"
archetype (template two), calibrated from card_02.png. Mirrors hub_geometry.py's
approach: box_2d permille [ymin,xmin,ymax,xmax], `type` for the text renderer
(header/text/icon), plus a `graph` type and a `decor` type the compositor
handles specially, and a stable `role` field independent of label text.

The step count is NOT dynamic: the timeline row is a fixed crop of card_02's
gradient ribbon (ribbon_asset.py) with six circles baked into its pixels, so
n_steps is pinned to 6 and the step x-positions come from the asset. KPI stat
count is fixed at 5, matching the reference.

The previous incarnation of this module was calibrated from card_06_boxes_er.json
and drew a thin-line/dot timeline with a per-step date row; both the date row and
the load_handplaced_reference() parser for that older reference are gone.
"""
import math

import ribbon_asset as ra

DEFAULT_W, DEFAULT_H = 1536, 1024

# --- title block (fixed) ---
# Left-aligned to match card_02, whose kicker/heading/subtitle start at x~125
# and whose heading ends at x=1066. This is not just cosmetic: it is what keeps
# the title clear of HEADER_DECOR_FRAC (which starts at x=1096). The old boxes
# were centered and up to 1290px wide, so a long heading ran under the top-right
# artwork -- and in the generate_card_full.py driver the decor is
# composited AFTER the text is rendered, so it would have veiled the headline.
# All three cx values are chosen so every box shares ONE left edge at
# x = 0.0814 * 1536 = 125px, matching card_02, where the kicker, heading and
# subtitle all start at x~125-128. render_text_timeline draws these three with
# halign="left" so short text stays on that edge instead of floating to the
# middle of its box.
# Heights are sized so the three ink bands land where card_02's do (kicker
# y 55..69, heading y 94..148, subtitle y 165..189) while the boxes stay
# disjoint: kicker 45..79, heading 82..159, subtitle 161..201.
# The heading is NOT sized by fit_size against its box height any more --
# render_text_timeline sizes it by width against TITLE_HEADING_CAP instead, so
# this box only has to be tall enough not to clip 55px of ink. Sizing it by
# height was what pinned the heading at 36px, and growing the box to compensate
# starved the kicker and subtitle of their own height.
# w=0.615 (945px) is just wider than card_02's own 938px heading, so a heading
# that long still fits on one line; longer ones shrink to fit.
# Kicker and subtitle are given the same generous width as the heading (right
# edge x=1070, still clear of the decor box at 1096). Because all three are
# left-aligned, extra width is invisible for short text and only stops long text
# from being shrunk -- the LLM's subtitles run noticeably longer than card_02's
# 9-word one.
TITLE_KICKER_FRAC = dict(cx=0.2314, cy=0.0605, w=0.300, h=0.0332)
TITLE_HEADING_FRAC = dict(cx=0.389, cy=0.1182, w=0.615, h=0.075)
TITLE_SUBTITLE_FRAC = dict(cx=0.389, cy=0.1855, w=0.615, h=0.039)

# --- timeline row (asset-locked, see ribbon_asset.py) ---
# The timeline row is not drawn procedurally: it is a fixed RGBA crop/render of
# a gradient ribbon-arrow (ribbon_asset.py / assets/ribbon_{n}step.png) whose
# numbered circles are baked into the pixels. So the step count is limited to
# whatever assets exist (ribbon_asset.available_steps()) and the step
# x-positions come from that asset's own measured circle centers rather than
# being spread across an x-range -- geometry and artwork cannot drift apart.
# There is no date row: card_02 shows only a colored step title + detail
# under each circle.
N_STEPS = ra.N_STEPS              # 6 -- the original, hand-measured default
#: icon box height/y scale with the chosen variant's own circle size (see
#: generate_timeline_layout); every ribbon variant is pasted so its circle
#: row lands at the SAME canvas y (ribbon_asset.get_variant's band_y0 is
#: computed for that), so TIMELINE_ICON_CY alone stays a fixed constant.
TIMELINE_ICON_CY = ra.CIRCLE_CY_PX / DEFAULT_H
#: Text rows under the ribbon. Both boxes are sized to hold their TWO-LINE
#: rendered block rather than card_02's measured ink band: a 2-line step title at
#: 22px is 68px tall and a 2-line detail at 18px is 58px, and draw_block centres
#: the block in its box, so undersized boxes let the two rows overlap (they did,
#: once the detail text grew). 384px (circle bottoms) -> 525px (stat badge box)
#: gives 141px: 3px + 68 + 9px gap + 58 + 3px.
TIMELINE_TITLE_CY = 0.4111
TIMELINE_TITLE_H = 0.0664
# Pulled up from 0.4814. That left 26px of clear space between the step title's
# last line and the detail's first, against only ~12px between the lines WITHIN
# each block, so the detail read as detached from its title. 0.4707 brings it to
# ~15px. The 2px of box overlap with the title box above is harmless: draw_block
# centres each block inside its box, and both blocks are shorter than the boxes
# by the fonts' metric padding.
TIMELINE_DETAIL_CY = 0.4707
TIMELINE_DETAIL_H = 0.0566
#: The step title/detail columns JUSTIFY to fill the row: every column gets one
#: uniform width (uniform so the group-sized fonts stay consistent), set to the
#: SMALLEST gap between adjacent circles minus a small gutter. That's as wide as
#: the columns can be without a narrow gap letting two of them overlap, so a
#: lower step count (wider circle spacing) yields proportionally WIDER text
#: columns spanning the card, instead of a fixed narrow box under each circle.
#: n=6's even 0.15625 pitch -> 0.15625 - 0.008 = 0.148, matching card_02's ~0.15.
TIMELINE_COL_GUTTER = 0.008


def timeline_step_width(positions: list[float]) -> float:
    """Uniform justified column width given the circle x-fractions (see above)."""
    if len(positions) < 2:
        return 0.30
    min_gap = min(b - a for a, b in zip(positions, positions[1:]))
    return min_gap - TIMELINE_COL_GUTTER

# --- KPI stat row (fixed at 5, left ~62% of the row; graph takes the rest) ---
N_STATS = 5
# The stat row keeps its original x-span and box width (0.080/0.5605/0.12), so
# stat labels and numbers get their full font sizes back -- both are group-sized
# from the narrowest member, so shrinking the box shrank the type on every card.
# Room for stat_number_4's 184px-wide box (right edge x=953) comes from GRAPH_FRAC
# below, which was narrowed by 25% and now starts at x=1048 instead of x=907.
# Spread so the five cells come out EQUAL while the rightmost divider stays at
# x=993, just left of the chart. composite_timeline closes the last cell a
# half-pitch past the final stat, so pitch is fixed by
# (993 - left_margin) / 5 = 192.5px: centres land on 127/319/512/704/897 and the
# dividers on 223/415/608/800/993. The previous 0.080..0.5605 span gave a 184.5px
# pitch, which left the fifth cell 40px wider than the rest.
STAT_X_START = 0.08252
STAT_X_END = 0.58382
# Icon size and _BADGE_SCALE=1.7 are the originals (154px badge -> ~116px
# rendered icon). Only the ROW POSITION moved: the whole cluster shifts down,
# because the ribbon layout's detail row now ends at y=513 and a 154px badge
# centered at the old cy=0.548 would have its top edge at y=484, 29px inside it.
# The 340px between the detail row and the banner panel fits badge+number+label
# with ~13/4/8px gaps -- the self-test below asserts all three.
STAT_ICON_CY = 0.588
STAT_ICON_FRAC = (0.059, 0.094)
STAT_NUMBER_CY = 0.695
STAT_NUMBER_H = 0.055
# label box top pinned close to the number's bottom (0.7225); h shrunk from
# 0.070 -- draw_block centres text within the FULL box height regardless of
# how many lines it wraps to, so the old, taller box read as a big gap under
# the number even though the two boxes' own edges were only ~8px apart.
STAT_LABEL_CY = 0.753
STAT_LABEL_H = 0.050
STAT_BOX_W = 0.12

# --- chart (fixed box; matplotlib-rendered image gets pasted here) ---
# Moved down from cy=0.625 to card_02's chart block height (y 550..810): the old
# box's top edge sat at y=471, which the ribbon layout's detail row (ending at
# y=513) ran straight into -- the geometry preview caught the overlap on
# timeline_detail_3/4/5.
# Width is then 25% narrower than card_02's own chart (0.367 -> 0.2752), with the
# right edge pinned; the ~141px freed on the left is what lets the stat row keep
# its original full-width boxes instead of being squeezed.
GRAPH_FRAC = dict(cx=0.8199, cy=0.6675, w=0.2752, h=0.255)

# --- card-number chip, top-left (drawn by composite_timeline, not generated) ---
# Matches card_02's "02" badge: a navy rounded square at x 44..102, y 39..94,
# sitting just left of the kicker/heading column (which starts at x=125).
# It carries no LLM content -- the digits come from the pipeline's --card-id --
# so geometry gives it a static label to satisfy fill_timeline_content's
# "every box must be filled" check.
CARD_NUMBER_FRAC = dict(cx=0.04753, cy=0.06494, w=0.03776, h=0.05371)

# --- top-right header decoration (diffusion-generated, pasted translucent) ---
# Mirrors where card_02 carries its hand-made healthcare artwork: x 1096..1520,
# y 26..232, which clears the title heading (it ends around x=1070). Emitted
# with type "decor" -- deliberately NOT "icon": load_icon_jobs() would then
# batch it with the real icons and hand it the small-centered-object-on-white
# icon style prompt, which is wrong for a wide scene illustration. "decor" is
# also invisible to render_text_timeline (it whitelists only text/header) and
# to every marker/underline/divider loop, while content_mask still reserves the
# box in the Klein9B background mask automatically.
HEADER_DECOR_FRAC = dict(cx=0.852, cy=0.126, w=0.277, h=0.201)

# --- closing banner (fixed) ---
# h shrunk from 0.21 -- this box's own height (not the heading/text) drives
# both the pale panel's height in composite_timeline.bake_banner_band() AND
# the icon's rendered pixel size in composite_timeline's place_icon() call
# (badge_d = min(box_w_px, box_h_px)). Keep h small to keep the panel short;
# composite_timeline.py compensates with icon_scale so the pasted icon still
# renders at its old visual size, overflowing this now-smaller box.
# The banner no longer carries a generated ICON on its left. Instead two
# translucent illustrations bookend it -- same treatment as header_decor, one at
# each end of the panel -- with the heading/text re-centred on the card between
# them (they used to sit at cx=0.515, nudged right to clear the icon).
# Boxes are mirrored about the card centre: 70..350 and 1187..1467, leaving a
# 30px gap either side of the 380..1156 text column.
# The two decor boxes define the panel's extent, so their y-range sets where the
# panel sits: 849..973 + bake_pale_panel's pad_y=24 puts the panel at 825..997,
# matching card_02's own banner (measured 825..997, i.e. a 26px bottom margin
# instead of sitting flush against the canvas edge as it used to).
BANNER_DECOR_LEFT_FRAC = dict(cx=0.1367, cy=0.8896, w=0.1823, h=0.123)
BANNER_DECOR_RIGHT_FRAC = dict(cx=0.8639, cy=0.8896, w=0.1823, h=0.123)
# Text column begins to the right of the icon and shares one left edge.
# cy nudged down from 0.875/0.93 so the padded panel's bottom edge in
# bake_banner_band() actually reaches (and clamps flush to) the canvas
# bottom, instead of leaving a visible gap below it.
# heading/text enlarged again (top edge of heading held fixed so the panel
# itself doesn't grow -- it eats into what used to be blank gap between
# heading and text instead), per request to bump both up and tighten the
# gap between them.
# Positioned so the rendered ink lands on card_02's own banner bands: heading
# y 865..911 (47px of ink -- render_text_timeline width-sizes it against
# BANNER_HEADING_CAP rather than fit_size, which held it to 31px) and supporting
# text y 928..952.
# Widened 0.505 -> 0.52 (x 368..1168, still 18px clear of the bookends) and the
# text band deepened to hold a single 40px line -- render_text_timeline doubled
# banner_text's cap from 20px.
# Widened again 0.52 -> 0.56 (x 337..1199) per request for more room for the
# closing line to wrap into -- the decor bookends (x ending 350 / starting
# 1187) have generous empty padding baked around their own art, so a few px
# of box overlap at the outer edge doesn't touch visible ink.
# heading h shrunk 0.055 -> 0.045 with its TOP edge pinned (cy dropped just
# enough to hold it) -- the panel's own extent is set by the decor bookends,
# not by heading/text, so this only opens a gap before banner_text without
# touching the panel background at all.
BANNER_HEADING_FRAC = dict(cx=0.5, cy=0.854, w=0.56, h=0.045)
BANNER_TEXT_FRAC = dict(cx=0.5, cy=0.915, w=0.56, h=0.041)
# background band behind the whole banner row
BANNER_BG_FRAC = dict(cx=0.5, cy=0.91, w=0.965, h=0.155)


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def step_positions(n: int = N_STEPS) -> list[float]:
    """x-fractions of the n-step ribbon variant's circle centers.

    Asset-locked, so `n` must be one of ribbon_asset.available_steps() -- each
    variant's circles are baked into its own pixels and cannot be re-spaced."""
    return [cx / DEFAULT_W for cx in ra.get_variant(n).circle_cx_px]


def stat_positions(n: int = N_STATS) -> list[float]:
    if n == 1:
        return [(STAT_X_START + STAT_X_END) / 2]
    step = (STAT_X_END - STAT_X_START) / (n - 1)
    return [STAT_X_START + i * step for i in range(n)]


def generate_timeline_layout(n_steps: int = N_STEPS, n_stats: int = N_STATS,
                              W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    boxes = []

    def add(role, box_type, cx, cy, w, h, label=""):
        boxes.append({
            "box_2d": _box_from_center(cx, cy, w, h),
            # "" means the fill stage must supply content; a non-empty label here
            # is for boxes whose content isn't LLM-authored (see card_number)
            "label": label,
            "type": box_type,
            "role": role,
        })

    c = CARD_NUMBER_FRAC
    add("card_number", "decor", c["cx"], c["cy"], c["w"], c["h"],
        label="decor: card number chip")
    t = TITLE_KICKER_FRAC
    add("title_kicker", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_HEADING_FRAC
    add("title_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_SUBTITLE_FRAC
    add("title_subtitle", "text", t["cx"], t["cy"], t["w"], t["h"])

    variant = ra.get_variant(n_steps)
    icon_w = variant.icon_box_px / W
    icon_h = variant.icon_box_px / H
    positions = step_positions(n_steps)
    step_w = timeline_step_width(positions)

    for i, cx in enumerate(positions):
        # type "icon" (was "marker", a plain drawn dot) -- each step now gets a
        # real diffusion-generated icon pasted into the ribbon's white circle,
        # so these MUST be picked up by load_icon_jobs()'s type=="icon" filter
        add(f"timeline_icon_{i}", "icon", cx, TIMELINE_ICON_CY, icon_w, icon_h)
        add(f"timeline_title_{i}", "header", cx, TIMELINE_TITLE_CY,
            step_w, TIMELINE_TITLE_H)
        add(f"timeline_detail_{i}", "text", cx, TIMELINE_DETAIL_CY,
            step_w, TIMELINE_DETAIL_H)

    for j, cx in enumerate(stat_positions(n_stats)):
        add(f"stat_icon_{j}", "icon", cx, STAT_ICON_CY, *STAT_ICON_FRAC)
        add(f"stat_number_{j}", "header", cx, STAT_NUMBER_CY, STAT_BOX_W, STAT_NUMBER_H)
        add(f"stat_label_{j}", "text", cx, STAT_LABEL_CY, STAT_BOX_W, STAT_LABEL_H)

    g = GRAPH_FRAC
    add("graph", "graph", g["cx"], g["cy"], g["w"], g["h"])

    b = BANNER_DECOR_LEFT_FRAC
    add("banner_decor_left", "decor", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_DECOR_RIGHT_FRAC
    add("banner_decor_right", "decor", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_HEADING_FRAC
    add("banner_heading", "header", b["cx"], b["cy"], b["w"], b["h"])
    b = BANNER_TEXT_FRAC
    add("banner_text", "text", b["cx"], b["cy"], b["w"], b["h"])

    d = HEADER_DECOR_FRAC
    add("header_decor", "decor", d["cx"], d["cy"], d["w"], d["h"])

    return boxes


def _overlaps(a, b):
    return not (a[3] <= b[1] or a[1] >= b[3] or a[2] <= b[0] or a[0] >= b[2])


def _self_test(n_steps: int) -> None:
    variant = ra.get_variant(n_steps)
    layout = generate_timeline_layout(n_steps)
    # 1 card-number chip + 3 title + 3 per step + 3 per stat + 1 graph
    # + banner (2 decor bookends + heading + text) + 1 header decor
    expected = 1 + 3 + 3 * n_steps + 3 * N_STATS + 1 + 4 + 1
    assert len(layout) == expected, f"n={n_steps}: got {len(layout)}, expected {expected}"
    for b in layout:
        ymin, xmin, ymax, xmax = b["box_2d"]
        assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, b
    roles = [b["role"] for b in layout]
    assert len(set(roles)) == len(roles), f"n={n_steps}: duplicate role"

    # the ribbon's circles must actually contain their icon boxes, and the text
    # rows must clear both the circles above and the stat row below
    circle_bottom = (ra.CIRCLE_CY_PX + variant.circle_r_px) / DEFAULT_H * 1000
    title_top = min(b["box_2d"][0] for b in layout if b["role"].startswith("timeline_title_"))
    detail_bottom = max(b["box_2d"][2] for b in layout if b["role"].startswith("timeline_detail_"))
    stat_icon_top = min(b["box_2d"][0] for b in layout if b["role"].startswith("stat_icon_"))
    assert title_top > circle_bottom, (
        f"n={n_steps}: title row {title_top} overlaps circles {circle_bottom}")
    assert detail_bottom < stat_icon_top, (
        f"n={n_steps}: detail {detail_bottom} overlaps stat icons {stat_icon_top}")

    # A stat icon is pasted as a BADGE scaled up from its box by
    # composite_timeline._BADGE_SCALE, so the box clearing its neighbours proves
    # nothing -- check the rendered badge extent, which is what actually collided
    # with the detail row and the number row.
    badge_scale = 1.7           # keep in step with composite_timeline._BADGE_SCALE
    badge_d = min(STAT_ICON_FRAC[0] * DEFAULT_W, STAT_ICON_FRAC[1] * DEFAULT_H) * badge_scale
    badge_top = STAT_ICON_CY * DEFAULT_H - badge_d / 2
    badge_bottom = STAT_ICON_CY * DEFAULT_H + badge_d / 2
    detail_bottom_px = detail_bottom / 1000 * DEFAULT_H
    number_top_px = (STAT_NUMBER_CY - STAT_NUMBER_H / 2) * DEFAULT_H
    label_top_px = (STAT_LABEL_CY - STAT_LABEL_H / 2) * DEFAULT_H
    number_bottom_px = (STAT_NUMBER_CY + STAT_NUMBER_H / 2) * DEFAULT_H
    banner_top_px = (BANNER_BG_FRAC["cy"] - BANNER_BG_FRAC["h"] / 2) * DEFAULT_H
    assert badge_top > detail_bottom_px, (
        f"n={n_steps}: {badge_d:.0f}px stat badge starts at y={badge_top:.0f}, inside the "
        f"detail row which ends at y={detail_bottom_px:.0f}")
    assert badge_bottom < number_top_px, (
        f"n={n_steps}: stat badge ends at y={badge_bottom:.0f}, overlapping "
        f"stat_number at y={number_top_px:.0f}")
    assert number_bottom_px < label_top_px, f"n={n_steps}: stat_number overlaps stat_label"
    assert (STAT_LABEL_CY + STAT_LABEL_H / 2) * DEFAULT_H < banner_top_px, (
        f"n={n_steps}: stat_label runs into the banner panel")

    # the chart sits to the right of the stats and below the detail row -- it
    # used to reach up into timeline_detail_3/4/5
    # The decor wash is pasted after text rendering in the klein9b driver, so it
    # must not sit on top of any text box at all.
    decor = next(b["box_2d"] for b in layout if b["role"] == "header_decor")
    for b in layout:
        if b["type"] in ("text", "header"):
            assert not _overlaps(decor, b["box_2d"]), (
                f"n={n_steps}: header_decor overlaps {b['role']} -- it would veil rendered text")

    graph = next(b["box_2d"] for b in layout if b["role"] == "graph")
    for b in layout:
        if b["role"].startswith(("timeline_detail_", "stat_number_", "stat_label_")):
            assert not _overlaps(graph, b["box_2d"]), f"n={n_steps}: graph overlaps {b['role']}"

    # No two boxes in the same indexed row may overlap each other. Cheap, and it
    # catches the easy mistake of changing a row's x-span without also changing
    # its per-item box width.
    for prefix in ("timeline_icon_", "timeline_title_", "timeline_detail_",
                   "stat_icon_", "stat_number_", "stat_label_"):
        row = [b for b in layout if b["role"].startswith(prefix)]
        for a, b in zip(row, row[1:]):
            assert not _overlaps(a["box_2d"], b["box_2d"]), (
                f"n={n_steps}: {a['role']} overlaps {b['role']}")

    # Each icon box must be centered on its ribbon circle, and the icon actually
    # rendered into it must stay within the whited-out disc. The test is on the
    # RENDERED extent, not the box corners: icon_fill.fit_icon_to_box insets by
    # ICON_MARGIN_FRAC, so the box itself is deliberately a little wider than the
    # disc (matching card_02, whose own circle icons run right up to the ring).
    rendered_half = variant.icon_box_px * (1 - variant.icon_margin_frac) / 2
    assert rendered_half <= variant.circle_r_px, (
        f"n={n_steps}: rendered icon half-extent {rendered_half} exceeds "
        f"white disc {variant.circle_r_px}")
    for i, cx_px in enumerate(variant.circle_cx_px):
        ymin, xmin, ymax, xmax = next(
            b["box_2d"] for b in layout if b["role"] == f"timeline_icon_{i}")
        box_cx = (xmin + xmax) / 2 / 1000 * DEFAULT_W
        box_cy = (ymin + ymax) / 2 / 1000 * DEFAULT_H
        assert abs(box_cx - cx_px) <= 1, f"n={n_steps}: timeline_icon_{i} cx {box_cx} != circle {cx_px}"
        assert abs(box_cy - ra.CIRCLE_CY_PX) <= 1, (
            f"n={n_steps}: timeline_icon_{i} cy {box_cy} != circle {ra.CIRCLE_CY_PX}")
    print(f"n={n_steps}: {len(layout)} boxes OK  "
          f"(circles end {circle_bottom:.0f}, title {title_top}, "
          f"detail ends {detail_bottom}, stat icons {stat_icon_top})")


if __name__ == "__main__":
    for n in ra.available_steps():
        _self_test(n)

    bad_n = max(ra.available_steps()) + 1
    try:
        generate_timeline_layout(bad_n)
    except ValueError as e:
        print(f"n_steps={bad_n} correctly rejected: {e}")
    else:
        raise AssertionError(f"n_steps={bad_n} should have been rejected")
