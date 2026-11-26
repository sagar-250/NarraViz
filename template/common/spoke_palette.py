"""Shared per-item color palette, imported by composite_hub.py /
composite_timeline.py (icons) and render_text_04_white.py (subheadings) so
each repeating item's icon and its own subheading always share one color,
cycling through items (like a row of colored icon+label stat pairs) --
e.g. hub spokes (spoke_icon_N/spoke_subheading_N/spoke_text_N), timeline
steps (timeline_icon_N/timeline_title_N), and KPI stats
(stat_icon_N/stat_number_N/stat_label_N). Any role ending in `_<digits>`
gets a palette color, indexed by that trailing number; every other role
(hub, title, closing/banner) keeps its own fixed treatment via `default`.

The first six entries are sampled from card_02.png's step-title text, so the
timeline template's per-step text matches the gradient ribbon segment behind it
(navy -> blue -> teal -> coral -> orange -> gold). Entries 7 and 8 are carried
over from the previous palette purely so hub cards with 7-8 spokes don't wrap
back onto step 1's color; they are not part of the card_02 ramp.
"""
import colorsys
import re

SPOKE_PALETTE = [
    (23, 43, 85),     # deep navy
    (16, 80, 149),    # blue
    (15, 121, 154),   # teal
    (220, 65, 79),    # coral / red
    (218, 74, 19),    # orange
    (200, 123, 14),   # gold / amber
    (98, 46, 158),    # purple   (overflow only -- not in the card_02 ramp)
    (29, 135, 55),    # green    (overflow only -- not in the card_02 ramp)
]

#: Five-colour variant for rows of exactly 5 items, ending on gold. card_02's
#: five stat callouts run navy -> blue -> teal -> coral -> GOLD, skipping the
#: orange that sits fifth in the six-step ramp above -- indexing SPOKE_PALETTE
#: 0..4 for a 5-item row would stop at orange and never reach gold.
STAT_PALETTE = [
    SPOKE_PALETTE[0],   # deep navy
    SPOKE_PALETTE[1],   # blue
    SPOKE_PALETTE[2],   # teal
    SPOKE_PALETTE[3],   # coral / red
    SPOKE_PALETTE[5],   # gold / amber
]

_INDEXED_ROLE_RE = re.compile(r"_(\d+)$")


def _hsv_lerp(c0: tuple, c1: tuple, t: float) -> tuple:
    """Interpolate two RGB colors in HSV, rotating hue the short way (matches
    generate_ribbon_variants._hsv_lerp so the ribbon rings and these text colors
    track the same navy->gold progression)."""
    h0, s0, v0 = colorsys.rgb_to_hsv(*(x / 255 for x in c0))
    h1, s1, v1 = colorsys.rgb_to_hsv(*(x / 255 for x in c1))
    d = h1 - h0
    if d > 0.5:
        d -= 1.0
    elif d < -0.5:
        d += 1.0
    h, s, v = (h0 + d * t) % 1.0, s0 + (s1 - s0) * t, v0 + (v1 - v0) * t
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (round(r * 255), round(g * 255), round(b * 255))


def timeline_step_colors(n: int) -> list:
    """n text colors for an n-step timeline's step titles, so each title matches
    the hue of the ribbon circle it sits under for ANY step count.

    The ribbon's per-circle ring hues are an n-position sample of the BRIGHT
    anchor gradient (generate_ribbon_variants.ANCHOR_COLORS); these are the
    same n-position sample of the parallel DARK anchor set SPOKE_PALETTE[:6]
    (the readable card_02 text colors, same navy->blue->teal->coral->orange->
    gold order), so title and circle share a hue while the text stays dark
    enough to read on white. Reduces to SPOKE_PALETTE[:6] exactly at n=6."""
    anchors = SPOKE_PALETTE[:6]
    m = len(anchors) - 1
    out = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        pos = t * m
        lo = min(int(pos), m - 1)
        out.append(_hsv_lerp(anchors[lo], anchors[lo + 1], pos - lo))
    return out


def color_for_role(role: str, default: tuple, palette: list | None = None) -> tuple:
    """palette color for any role ending in `_N` (all roles sharing the same
    N -- e.g. spoke_icon_2/spoke_subheading_2 -- share the same color);
    `default` for every other (non-indexed) role.

    `palette` overrides SPOKE_PALETTE for callers whose row length differs from
    the six-step ramp (see STAT_PALETTE)."""
    m = _INDEXED_ROLE_RE.search(role)
    if not m:
        return default
    i = int(m.group(1))
    pal = palette or SPOKE_PALETTE
    return pal[i % len(pal)]
