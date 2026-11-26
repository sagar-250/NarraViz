"""Shared icon-fit helper: autocrop a generated icon to its visible
(non-transparent) bounding box before scaling it into a target on-card size.

Generated icons are diffused as dark linework on a plain white/transparent
canvas and often carry a wide blank margin inside that canvas (many icon
prompts explicitly ask for breathing room around the glyph). Naively
resizing the whole canvas to a target box size scales that blank margin
along with the glyph, so the glyph itself ends up smaller than intended --
this was originally solved only inside composite_comparison.py
(`_autocrop_visible`); extracted here so every compositor (dashboard, hub,
timeline, comparison) shares the identical fill-with-margin behavior
instead of four independent (and potentially drifting) copies.
"""
from PIL import Image


def autocrop_visible(icon: Image.Image, alpha_threshold: int = 10) -> Image.Image:
    """Crop an RGBA icon to the tight bounding box of its visible (non-near-
    transparent) pixels."""
    mask = icon.split()[-1].point(lambda p: 255 if p > alpha_threshold else 0)
    bbox = mask.getbbox()
    return icon.crop(bbox) if bbox else icon


def fit_icon_to_box(icon: Image.Image, side: float, margin_frac: float = 0.25) -> Image.Image:
    """Autocrop `icon` to its visible bbox, then scale (preserving aspect
    ratio) so its longer edge fills `side * (1 - margin_frac)` -- the glyph
    fills the target box with a proportional margin regardless of how much
    blank padding the source canvas carried. Callers paste the result
    centered on their own target point (its size may be smaller than
    `side` x `side` once cropped, so callers should re-read `.size` rather
    than assume `side` x `side`)."""
    icon = autocrop_visible(icon)
    iw, ih = icon.size
    target = side * (1.0 - margin_frac)
    fit = target / max(iw, ih)
    new_w, new_h = max(1, round(iw * fit)), max(1, round(ih * fit))
    return icon.resize((new_w, new_h), Image.LANCZOS)
