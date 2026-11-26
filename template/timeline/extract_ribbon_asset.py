"""One-off: crop the gradient ribbon-arrow timeline row out of card_02.png and
turn it into a reusable RGBA asset (assets/ribbon_6step.png) with the six
illustrated icons inside its circles whited out, ready for our own generated
icons to be pasted in.

Kept in the repo (rather than run once and forgotten) so the asset can be
re-derived if card_02.png is re-exported or the measurements change. All the
measurements live in ribbon_asset.py.

    python3 extract_ribbon_asset.py            # -> assets/ribbon_6step.png
    python3 extract_ribbon_asset.py --preview  # also write a mid-gray proof sheet

Building the alpha channel is the whole difficulty here. A naive
"white pixels become transparent" key looks right at first and is badly wrong:
the white circle interiors, the white chevrons between circles, and the white
numerals inside the badge chips would all key to alpha 0, so whatever card
background sits behind the ribbon would show through them. Instead:

  soft     = clip(L1_distance(px, PAGE_BG) / SOFT_T, 0, 1)
             "how much ink is here" -- keeps the ribbon's soft fade at its
             left end and its feathered outer edges.
  exterior = flood-fill of the near-background mask, seeded from the crop's
             corners. Anything background-colored but NOT reachable from
             outside is an enclosed hole (disc interiors, chevrons, numerals).
  alpha    = max(soft, not exterior)

so enclosed holes get forced fully opaque while the outer boundary stays
feathered. scipy.ndimage.binary_fill_holes would be the obvious tool for this;
scipy is not installed in this environment, hence the PIL flood-fill.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import ribbon_asset as RA

REPO_ROOT = Path(__file__).parent.parent.parent
SRC_DEFAULT = REPO_ROOT / "card_02.png"

#: L1 distance from PAGE_BG below which a pixel is treated as nothing at all.
#: card_02 has a very faint cream page wash + speckle over the whole card
#: (measured l1 ~11-15) which would otherwise be baked into the asset as a
#: visible smudge above and below the ribbon. The ribbon's own palest real
#: pixel -- the tip of its left-end fade -- measures l1 ~38, so this cleanly
#: separates artwork from page texture.
FLOOR_T = 20.0
#: L1 distance at which a pixel counts as FULLY inked; between FLOOR_T and this
#: the alpha ramps, which is what keeps the left-end fade soft.
SOFT_T = 60.0
#: L1 below which a pixel is floodable background when finding the exterior.
#: Same as FLOOR_T so the page wash counts as background and the flood can
#: travel around it instead of being walled off by it.
BG_T = FLOOR_T


def _l1_from_bg(rgb: np.ndarray) -> np.ndarray:
    bg = np.array(RA.PAGE_BG, dtype=np.int16)
    return np.abs(rgb.astype(np.int16) - bg).sum(axis=2)


def _exterior_mask(l1: np.ndarray) -> np.ndarray:
    """True where a pixel is background AND reachable from outside the artwork.

    The crop is chosen so this is fully connected: its top row (y=239 in source
    coords) sits above every badge (top 244) and circle (top 244), its bottom
    row sits below every circle (bottom 384), and the columns left of the
    ribbon's start (x<9) and right of the arrow tip (x>1520) are background
    top-to-bottom. So seeding the four corners reaches all of it.
    """
    h, w = l1.shape
    # 255 = background-ish (floodable), 0 = ink (wall).
    # .copy() is REQUIRED: Image.fromarray() wraps the numpy buffer read-only,
    # and ImageDraw.floodfill() on a read-only image silently does nothing.
    flood = Image.fromarray(np.where(l1 <= BG_T, 255, 0).astype(np.uint8), mode="L").copy()
    for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if flood.getpixel(seed) == 255:
            ImageDraw.floodfill(flood, seed, 128, thresh=0)
    return np.array(flood) == 128


def _connected_to(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """1.0 on the connected component of `mask` containing `seed`, else 0.0.

    Same PIL flood-fill trick as _exterior_mask, in the opposite direction:
    here the mask itself is the floodable region. Stands in for
    scipy.ndimage.label, which isn't available (no scipy in this environment).
    """
    flood = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L").copy()
    if flood.getpixel(seed) != 255:
        raise SystemExit(f"seed {seed} is not inside the mask -- measurements drifted?")
    ImageDraw.floodfill(flood, seed, 128, thresh=0)
    return (np.array(flood) == 128).astype(np.float32)


def extract(src_path: Path, out_path: Path, preview: bool = False) -> Image.Image:
    src = Image.open(src_path).convert("RGB")
    if src.size != (RA.SRC_W, RA.SRC_H):
        raise SystemExit(
            f"{src_path} is {src.size}, expected {(RA.SRC_W, RA.SRC_H)} -- the "
            f"measurements in ribbon_asset.py are pixel-specific to that size")

    band = src.crop((0, RA.BAND_Y0, RA.SRC_W, RA.BAND_Y1))

    # --- 1. white out the six generated-icon slots ---
    # r=62 keeps clear of the colored ring (ink at r=64..69), so the ring and
    # the numbered badges survive untouched.
    cy = RA.circle_cy_in_band()
    d = ImageDraw.Draw(band)
    for cx in RA.CIRCLE_CX_PX:
        d.ellipse([cx - RA.WHITEOUT_R_PX, cy - RA.WHITEOUT_R_PX,
                   cx + RA.WHITEOUT_R_PX, cy + RA.WHITEOUT_R_PX],
                  fill=(255, 255, 255))

    # --- 2. build alpha: soft ink key, with enclosed holes forced opaque ---
    rgb = np.asarray(band)
    l1 = _l1_from_bg(rgb)
    soft = np.clip((l1 - FLOOR_T) / (SOFT_T - FLOOR_T), 0.0, 1.0)
    # An enclosed hole is background-COLORED *and* unreachable from outside.
    # Intersecting with `l1 <= BG_T` matters: ~exterior on its own also covers
    # every ink pixel (ink is a flood wall, so it is never reached), which would
    # force the whole ribbon to flat full opacity and wipe out the soft ramp.
    hole = (l1 <= BG_T) & ~_exterior_mask(l1)
    alpha = np.maximum(soft, hole.astype(np.float32))

    # --- 3. force the circle and badge discs opaque ---
    # The flood-fill alone is not enough here. The whited-out disc interiors
    # read as background, and five of the six rings turned out not to be
    # watertight (the badge chip overlaps the ring, and the ribbon crosses it),
    # so the exterior flood leaks in and the interiors key transparent -- the
    # card background then shows straight through each circle. Stamping the
    # discs opaque is unconditional and cheap, so do it regardless of what the
    # flood decided. Badge numerals are already caught by the flood, but the
    # same stamp covers them for free.
    ys, xs = np.mgrid[0:alpha.shape[0], 0:alpha.shape[1]]
    for cx in RA.CIRCLE_CX_PX:
        alpha[(xs - cx) ** 2 + (ys - cy) ** 2 <= RA.OPAQUE_R_PX ** 2] = 1.0
    by = RA.BADGE_CY_PX - RA.BAND_Y0
    for bx in RA.BADGE_CX_PX:
        alpha[(xs - bx) ** 2 + (ys - by) ** 2 <= RA.BADGE_OPAQUE_R_PX ** 2] = 1.0

    # --- 4. drop anything not connected to the ribbon itself ---
    # The crop's top edge clips the bottom few pixels of card_02's top-right
    # header artwork, leaving a small pale sliver floating above circle 6. Every
    # real part of the ribbon is mutually connected (each badge overlaps its
    # circle, each circle meets the spine, the spine runs into the arrowhead),
    # so flooding outward from one circle center reaches all of the artwork and
    # nothing else.
    alpha *= _connected_to(alpha > 0.0, (RA.CIRCLE_CX_PX[0], cy))

    out = np.dstack([rgb, (alpha * 255).round().astype(np.uint8)])
    asset = Image.fromarray(out, mode="RGBA")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    asset.save(out_path)
    opaque = int((alpha >= 0.999).sum())
    clear = int((alpha <= 0.001).sum())
    print(f"saved {out_path}  {asset.size}  "
          f"opaque={opaque} clear={clear} partial={alpha.size - opaque - clear}")

    if preview:
        proof = Image.new("RGBA", asset.size, (128, 128, 128, 255))
        proof.alpha_composite(asset)
        proof_path = out_path.with_name(out_path.stem + "__on_gray.png")
        proof.convert("RGB").save(proof_path)
        print(f"saved {proof_path}  (circles/chevrons/numerals must read as "
              f"solid white, not gray)")
    return asset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--out", type=Path, default=RA.ASSET_PATH)
    ap.add_argument("--preview", action="store_true",
                     help="also write a mid-gray proof sheet to eyeball the alpha")
    args = ap.parse_args()
    extract(args.src, args.out, args.preview)


if __name__ == "__main__":
    main()
