"""Generate the wide translucent "decor" illustration that sits in a card's
top-right corner (role `header_decor`), on FLUX.1-schnell.

Deliberately separate from generate_icons_04_schnell.generate_icons():

  * The prompt is a SCENE prompt, not an icon prompt. ICON_STYLE_SUFFIX /
    TIMELINE_LINE_STYLE both demand one small centered object with a wide empty
    margin, which is exactly wrong for a wide multi-object background wash.
  * The aspect ratio is wide (~1.83:1), not the square GEN_RES the icon batch
    uses, so it cannot ride along in that single batched diffusion call.

It shares the schnell pipeline singleton with generate_icons_04_schnell, so
whichever runs second pays no model-load cost.

The image comes back as art on a white field; the caller is responsible for
keying out the white and knocking the alpha back (composite_timeline.py does
this via to_transparent_icon() + _DECOR_OPACITY) -- this module only produces
the raw render.
"""
import time
from pathlib import Path

from generate_icons_04_schnell import SEED, STEPS, get_pipeline

#: both %16==0, roughly the 2.06:1 aspect of timeline_geometry.HEADER_DECOR_FRAC
DECOR_W, DECOR_H = 704, 384
#: for the closing banner's bookends, whose boxes are ~280x107 (2.6:1)
BANNER_DECOR_W, BANNER_DECOR_H = 704, 272

DECOR_STYLE = (
    "soft airbrushed painterly editorial illustration, a loose scene of a few "
    "related objects grouped asymmetrically, muted pastel palette of pale "
    "blues and soft greys, gentle even lighting, thin delicate linework, "
    "generous empty space around and between the objects, flat plain pure "
    "white background, no scenery fill, no ground plane, no border, no frame, "
    "no vignette, no text, no letters, no numbers, no watermark, no logo"
)


#: The banner bookends are pasted at ~280x107 -- a 2.5x downscale from the
#: generated 704x272 -- and sit on a tinted panel rather than white. DECOR_STYLE's
#: "generous empty space" wording produced art that was only ~1% non-white, which
#: vanished completely at that size and opacity. This asks for fewer, bigger,
#: bolder objects that fill the frame.
BANNER_DECOR_STYLE = (
    "soft airbrushed painterly editorial illustration, 2 or 3 large simple "
    "objects filling the frame edge to edge, bold clear shapes, confident "
    "medium-weight outlines, muted but clearly visible blue and grey tones, "
    "minimal empty space, flat plain pure white background, no scenery fill, "
    "no border, no frame, no vignette, no text, no letters, no numbers, "
    "no watermark, no logo"
)


#: the two corner "scene" illustrations flanking a card's title (hero /
#: comparison / hub side_decor_left|right). Generated SQUARE -- each composite
#: resizes the art to its own decor box and applies its own organic vignette +
#: opacity (comparison 0.92, hub/hero 0.50), so the aspect here doesn't matter.
#: Bold flat colors that FILL the frame: a pale wash disappears once the
#: compositor knocks the alpha back, the same lesson BANNER_DECOR_STYLE learned.
#: left and right carry DIFFERENT descriptions, so -- unlike the banner bookend,
#: which is generated once and mirrored -- they are generated independently.
SIDE_DECOR_W, SIDE_DECOR_H = 448, 448
SIDE_DECOR_STYLE = (
    "flat vector illustration scene that fills the frame, clean bold colors, "
    "simple shapes, plain solid white background, no text, no letters, no "
    "numbers, no border, no frame, no watermark, no logo"
)


def prompt_for_decor(desc: str, style: str = DECOR_STYLE) -> str:
    return f"{desc}, {style}"


def generate_decor(desc: str, out_path: Path, seed: int = SEED,
                    width: int = DECOR_W, height: int = DECOR_H,
                    steps: int = STEPS, style: str = DECOR_STYLE) -> Path:
    """Diffuse one wide decor illustration for `desc` and save it to out_path."""
    import torch

    assert width % 16 == 0 and height % 16 == 0, (width, height)
    pipe = get_pipeline()
    prompt = prompt_for_decor(desc, style)

    t0 = time.time()
    img = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=0.0,
        # offset the seed off the icon batch's range (SEED+1..SEED+n_icons) so
        # the decor doesn't collide with an icon's noise
        generator=torch.Generator("cuda").manual_seed(seed + 1000),
    ).images[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"  decor ({desc!r}) -> {out_path}  ({time.time() - t0:.1f}s)")
    return out_path


def decor_desc_from_boxes(boxes: list[dict], role: str = "header_decor") -> str | None:
    """Pull a decor role's description out of a filled boxes list. Returns None
    when the layout has no such box, so callers can skip cleanly."""
    for b in boxes:
        if b["role"] == role:
            label = b["label"]
            return label.split(":", 1)[1].strip() if ":" in label else label
    return None


def generate_card_decor(boxes: list[dict], out_dir: Path, card_tag: str,
                         seed: int = SEED, steps: int = STEPS) -> list[Path]:
    """Diffuse every decor image a card needs, skipping any role the layout
    doesn't have (so this one function serves all five templates):
      * `header_decor`      -- wide top-right wash (timeline)
      * `banner_decor_left` -- one banner bookend, mirrored to the right end by
                               the compositor (timeline, dashboard)
      * `side_decor_left|right` -- two corner scenes flanking the title, each
                               from its OWN description (hero, comparison, hub)
    Returns the paths actually written."""
    written = []
    header = decor_desc_from_boxes(boxes, "header_decor")
    if header:
        written.append(generate_decor(
            header, out_dir / f"card_{card_tag}_header_decor.png",
            seed=seed, steps=steps))
    banner = decor_desc_from_boxes(boxes, "banner_decor_left")
    if banner:
        written.append(generate_decor(
            banner, out_dir / f"card_{card_tag}_banner_decor.png",
            seed=seed + 1, steps=steps, style=BANNER_DECOR_STYLE,
            width=BANNER_DECOR_W, height=BANNER_DECOR_H))
    # corner scene illustrations. Absent from timeline/dashboard layouts ->
    # decor_desc_from_boxes returns None and they're skipped there.
    for i, role in enumerate(("side_decor_left", "side_decor_right")):
        desc = decor_desc_from_boxes(boxes, role)
        if desc:
            written.append(generate_decor(
                desc, out_dir / f"card_{card_tag}_{role}.png",
                seed=seed + 2 + i, steps=steps, style=SIDE_DECOR_STYLE,
                width=SIDE_DECOR_W, height=SIDE_DECOR_H))
    return written
