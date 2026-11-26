"""One-off: crop the wavy connector + numbered nodes (01..05) out of
card_00.png and turn it into a reusable RGBA asset (assets/hero_connector.png)
so the hero template can stamp card_00's hand-made connector straight onto its
background instead of drawing a wave procedurally.

The hero card ALWAYS has exactly 5 spokes, so the 5 node positions are baked
into the asset's pixels (like template/dashboard's ribbon_6step asset) and the
node x-centers are asset-locked in hero_asset.py.

Alpha recipe (simpler than the ribbon's -- no enclosed holes to force opaque):
the connector is thin colored line art (a left-to-right gradient wave, five
node rings, and the "01".."05" numerals) on the light page wash. A soft
distance-from-background key keeps the colored ink and lets the node interiors
(page-coloured) stay transparent, which is what we want -- the card background
shows through them.

    python3 extract_connector_asset.py            # -> assets/hero_connector.png
    python3 extract_connector_asset.py --preview  # also a mid-gray proof sheet
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import hero_asset as HA

REPO_ROOT = Path(__file__).parent.parent.parent
SRC_DEFAULT = REPO_ROOT / "card_00.png"

#: L1-from-background floor: below this a pixel is page wash / faint bg texture
#: and keys fully transparent (card_00's flowy background has faint colored
#: streaks that would otherwise smudge into the asset).
FLOOR_T = 42.0
#: L1 at which a pixel is fully inked; between the two the alpha ramps so the
#: wave's antialiased edges stay soft.
SOFT_T = 110.0


def _l1_from_bg(rgb: np.ndarray) -> np.ndarray:
    bg = np.array(HA.PAGE_BG, dtype=np.int16)
    return np.abs(rgb.astype(np.int16) - bg).sum(axis=2)


def _connected_to_any(mask: np.ndarray, seeds: list[tuple[int, int]]) -> np.ndarray:
    """Union of the mask's connected components containing any of `seeds`.
    Drops faint background specks that survive the soft key but aren't part of
    the one continuous wave. PIL flood-fill stands in for scipy.ndimage.label."""
    flood = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L").copy()
    keep = np.zeros(mask.shape, dtype=bool)
    for sx, sy in seeds:
        if flood.getpixel((sx, sy)) == 255:
            ImageDraw.floodfill(flood, (sx, sy), 128, thresh=0)
    return np.array(flood) == 128


def extract(src_path: Path, out_path: Path, preview: bool = False) -> Image.Image:
    src = Image.open(src_path).convert("RGB")
    if src.size != (HA.SRC_W, HA.SRC_H):
        raise SystemExit(f"{src_path} is {src.size}, expected {(HA.SRC_W, HA.SRC_H)}")

    band = src.crop((0, HA.CONN_Y0, HA.SRC_W, HA.CONN_Y1))
    rgb = np.asarray(band)
    l1 = _l1_from_bg(rgb)
    alpha = np.clip((l1 - FLOOR_T) / (SOFT_T - FLOOR_T), 0.0, 1.0)
    # FLOOR_T already drops the page wash; the wave/nodes/numerals are the only
    # strong ink in this thin band, so no connected-component cleanup is needed
    # (and node interiors stay transparent, which is what we want).

    out = np.dstack([rgb, (alpha * 255).round().astype(np.uint8)])
    asset = Image.fromarray(out, mode="RGBA")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    asset.save(out_path)
    print(f"saved {out_path}  {asset.size}  "
          f"opaque={int((alpha>=0.999).sum())} clear={int((alpha<=0.001).sum())}")

    if preview:
        proof = Image.new("RGBA", asset.size, (128, 128, 128, 255))
        proof.alpha_composite(asset)
        pp = out_path.with_name(out_path.stem + "__on_gray.png")
        proof.convert("RGB").save(pp)
        print(f"saved {pp}")
    return asset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--out", type=Path, default=HA.CONNECTOR_PATH)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    extract(args.src, args.out, args.preview)


if __name__ == "__main__":
    main()
