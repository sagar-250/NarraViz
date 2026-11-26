"""Shared FLUX.2-klein background style vocabulary + prompt builder.

Lifted out of template/comparison/generate_background_klein.py so every template's
generate_card_full.py can import the design/color vocabulary and the prompt
builder from one place in template/common/ (the shared "utils" package) instead of
reaching into the comparison template. generate_background_klein.py re-exports these
names for backward compatibility with its own CLI and the comparison-internal helpers
that still import them.

Keep STYLES / COLOR_WORDS in sync with infographic_pipeline/extraction/planner.py's
BG_STYLES / BG_COLORS.

Pure data + string formatting -- no torch, no diffusers, no template imports.
"""

# Shared "base" scene across all designs: plain white, no ribbon shapes --
# only each design's own accent (confetti/constellation/etc.) is layered on.
BASE = (
    "clean corporate infographic background, plain flat pure white backdrop, "
    "large empty white center, elegant minimal design, no text, no watermark, "
    "no logo, no ribbons, no ink wash, no swirls"
)
COLOR_WORDS = {
    "navy": "navy blue",
    "forest": "forest green",
    "burgundy": "deep burgundy red",
    "charcoal": "charcoal grey",
    "bronze": "bronze brown",
    "plum": "plum purple",
    "rust": "rust orange",
    "teal": "deep teal",
    "emerald": "emerald green",   # back-compat alias -> forest green family
}
STYLES = {
    "confetti_sparkle": (
        "{base}, delicate scattered gold confetti flecks and small sparkle "
        "stars concentrated near the edges, sparse and light"
    ),
    "constellation_mesh": (
        "{base}, a fine dotted gold constellation network of small dots "
        "connected by hairline threads, concentrated near the edges"
    ),
    "translucent_ribbon": (
        "{base}, soft flowing translucent ribbon shapes draped across the "
        "corners and edges only, delicate semi-transparent silk-like ribbons "
        "in soft muted {color} tones, gentle folds, light-catching sheen, "
        "subtle layered overlapping translucency, medium opacity, painterly "
        "brush texture"
    ),
    "studio_gradient": (
        "{base}, smooth soft gradient from a soft pale {color} tint around "
        "the edges to clean bright off-white in the center, gentle radial "
        "studio light, faint subtle bokeh and soft depth of field, delicate "
        "fine paper grain, photographic soft-focus feel"
    ),
    "dashboard_panel": (
        "{base}, a few faint thin {color} hairline ruler-tick marks and "
        "corner registration lines confined only to the far corners and "
        "outer margins, absolutely no shapes or lines anywhere near the "
        "center, ultra minimal technical blueprint accent, crisp flat "
        "modern corporate style"
    ),
}


def build_prompt(design: str, color: str) -> str:
    color_word = COLOR_WORDS[color]
    base = BASE.format(color=color_word)
    return STYLES[design].format(base=base, color=color_word)
