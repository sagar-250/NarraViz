"""Shared accent-color palette + helpers, keyed by a short color WORD that the
LLM picks per card (infographic_pipeline planner BG_COLORS) and that every
template threads through as `--color`. The word is also carried on background /
canvas filenames as a "__<color>" suffix, so a compositor that only has the
filename can still recover the color.

The chosen color drives THREE things on a card (not just the -- currently
unused -- diffused background):
  * ACCENT_COLORS[word]      -- the mid accent (connector arrows, dots, etc.)
  * heading_color_for(word)  -- a DARKENED accent for the main heading text
  * band_color_for(word)     -- a DEEP accent for the solid closing-banner band
                                (and the fallback tint when a template has no
                                pre-generated banner_<color> asset)
so the heading and the banner read as one color system.

The palette is the 8-color set the banner assets are cut in
(template/tree/assets, template/comparison/assets): navy, forest, burgundy,
charcoal, bronze, plum, rust, teal. `emerald` is kept as a back-compat alias
for forest (older facts.json may still say "emerald").
"""
import re
from pathlib import Path

ACCENT_COLORS = {
    "navy":     (33, 80, 140),
    "forest":   (24, 96, 54),
    "burgundy": (165, 39, 79),
    "charcoal": (70, 75, 83),
    "bronze":   (150, 100, 45),
    "plum":     (120, 54, 92),
    "rust":     (176, 66, 28),
    "teal":     (18, 110, 102),
    "emerald":  (24, 96, 54),   # back-compat alias -> forest green
}
_DEFAULT_ACCENT = (214, 168, 58)  # gold fallback if the color can't be parsed
_HEADING_DARKEN = 0.72            # main-heading shade = accent * this
_BAND_DARKEN = 0.62               # deep banner-band shade = accent * this
_PANEL_LIGHTEN = 0.70            # pale banner-PANEL tint = accent blended this
                                 # far toward white (keeps dark text readable)
_COLOR_RE = re.compile(r"__(\w+)\.png$")


def color_name_for(path: Path | str) -> str | None:
    """The color WORD from a filename's "__<color>" suffix (or None)."""
    m = _COLOR_RE.search(Path(path).name)
    return m.group(1) if m and m.group(1) in ACCENT_COLORS else None


def _accent_color_for(background_path: Path) -> tuple:
    name = color_name_for(background_path)
    return ACCENT_COLORS[name] if name else _DEFAULT_ACCENT


def _scale(rgb: tuple, k: float) -> tuple:
    return tuple(int(c * k) for c in rgb)


def accent_for(color: str | None) -> tuple:
    """Mid accent RGB for a color word (gold fallback for unknown/None)."""
    return ACCENT_COLORS.get(color, _DEFAULT_ACCENT)


def heading_color_for(color: str | None, default: tuple = (30, 41, 110)) -> tuple:
    """Darkened accent for the main heading text -- dark enough to read on the
    white card body while sharing the card's chosen hue. `default` (deep navy)
    is returned when the color is unknown/None so callers that don't pass a
    color keep the legacy fixed navy heading."""
    if color not in ACCENT_COLORS:
        return default
    return _scale(ACCENT_COLORS[color], _HEADING_DARKEN)


def band_color_for(color: str | None, default: tuple = (20, 49, 86)) -> tuple:
    """Deep accent for the solid closing-banner band (gold/white text reads on
    it). `default` (deep navy) for unknown/None."""
    if color not in ACCENT_COLORS:
        return default
    return _scale(ACCENT_COLORS[color], _BAND_DARKEN)


def panel_tint_for(color: str | None, default: tuple = (169, 198, 219)) -> tuple:
    """PALE accent tint for the drawn closing-banner PANEL (hub / dashboard /
    timeline use a light rounded panel with dark text on it, not a deep band).
    The hue follows the card's chosen color instead of a fixed pale blue.
    `default` (the legacy pale blue) for unknown/None."""
    if color not in ACCENT_COLORS:
        return default
    return tuple(int(c + (255 - c) * _PANEL_LIGHTEN) for c in ACCENT_COLORS[color])
