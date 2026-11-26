"""One-off: crop the gradient ribbon-arrow step row out of info.png and turn it
into a reusable RGBA asset (assets/ribbon_6step.png) with the six illustrated
icons inside its circles whited out, ready for our own generated icons to be
pasted in.

The dashboard template's analogue of template/timeline/extract_ribbon_asset.py.
Same alpha recipe, different source image (info.png, not card_02.png) and
different measured constants (see ribbon_asset.py).

    python3 extract_ribbon_asset.py            # -> assets/ribbon_6step.png
    python3 extract_ribbon_asset.py --preview  # also write a mid-gray proof sheet

Building the alpha channel is the whole difficulty here. A naive
"white pixels become transparent" key looks right at first and is badly wrong:
the white circle interiors, the white chevrons between circles, and the white
numerals inside the badge chips would all key to alpha 0, so whatever card
background sits behind the ribbon would show through them. Instead:

  soft     = clip(L1_distance(px, PAGE_BG) / SOFT_T, 0, 1)
             "how much ink is here" -- keeps the ribbon's soft fade at its left
             end and its feathered outer edges.
  exterior = flood-fill of the near-background mask, seeded from the crop's
             corners. Anything background-colored but NOT reachable from outside
             is an enclosed hole (disc interiors, chevrons, numerals).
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
SRC_DEFAULT = REPO_ROOT / "info.png"

#: L1 distance from PAGE_BG below which a pixel is treated as nothing at all.
#: info.png has a faint cream page wash + speckle (measured l1 ~4-17) which would
#: otherwise be baked into the asset as a visible smudge above and below the
#: ribbon. The ribbon's own palest real pixels sit well above this, so it cleanly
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

    The crop is chosen so this is fully connected: its top row (y=200 in source
    coords) sits above every badge/circle (tops ~218), its bottom row sits below
    every circle (bottoms ~338), and the columns left of the ribbon's start and
    right of the arrow tip are background top-to-bottom. So seeding the four
    corners reaches all of it.

    The seeds are inset a few px from the exact corners: info.png carries a 1px
    gray frame around its whole edge, so the literal corner pixel is frame-gray
    (l1 ~142 from PAGE_BG), not floodable background -- (INSET, INSET) clears it.
    """
    h, w = l1.shape
    INSET = 3
    # 255 = background-ish (floodable), 0 = ink (wall).
    # .copy() is REQUIRED: Image.fromarray() wraps the numpy buffer read-only,
    # and ImageDraw.floodfill() on a read-only image silently does nothing.
    flood = Image.fromarray(np.where(l1 <= BG_T, 255, 0).astype(np.uint8), mode="L").copy()
    for seed in ((INSET, INSET), (w - 1 - INSET, INSET),
                 (INSET, h - 1 - INSET), (w - 1 - INSET, h - 1 - INSET)):
        if flood.getpixel(seed) == 255:
            ImageDraw.floodfill(flood, seed, 128, thresh=0)
    return np.array(flood) == 128


def _connected_to(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """1.0 on the connected component of `mask` containing `seed`, else 0.0.

    Same PIL flood-fill trick as _exterior_mask, in the opposite direction: here
    the mask itself is the floodable region. Stands in for scipy.ndimage.label,
    which isn't available (no scipy in this environment).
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
    # r=WHITEOUT_R_PX keeps clear of the colored ring, so the ring and the
    # numbered badges survive untouched.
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
    # The flood-fill alone is not enough here: the whited-out disc interiors read
    # as background, and where a badge/bar overlaps a ring the exterior flood can
    # leak in and key the interior transparent -- the card background then shows
    # straight through each circle. Stamping the discs opaque is unconditional and
    # cheap, so do it regardless of what the flood decided. Badge numerals are
    # already caught by the flood, but the same stamp covers them for free.
    ys, xs = np.mgrid[0:alpha.shape[0], 0:alpha.shape[1]]
    for cx in RA.CIRCLE_CX_PX:
        alpha[(xs - cx) ** 2 + (ys - cy) ** 2 <= RA.OPAQUE_R_PX ** 2] = 1.0
    by = RA.BADGE_CY_PX - RA.BAND_Y0
    rx, ry = RA.BADGE_OPAQUE_RX_PX, RA.BADGE_OPAQUE_RY_PX
    for bx in RA.BADGE_CX_PX:
        alpha[((xs - bx) / rx) ** 2 + ((ys - by) / ry) ** 2 <= 1.0] = 1.0

    # --- 4. drop anything not connected to the ribbon itself ---
    # The crop's top edge can clip a few descenders off the italic kicker line
    # above circle 1, leaving small pale specks floating over the ribbon. Every
    # real part of the ribbon is mutually connected (each badge overlaps its
    # circle, each circle meets the spine, the spine runs into the arrowhead), so
    # flooding outward from one circle center reaches all of the artwork and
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
