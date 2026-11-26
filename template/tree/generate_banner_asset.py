"""Generate the tree template's closing-banner background asset via gpt-image-2
through the LLM proxy -- replacing composite_tree's flat rounded-rectangle +
hand-drawn PIL arcs with a real illustrated band matching card_05.png: a solid
deep accent-colored field with a thin light-gold wavy ribbon sweeping the
bottom-right corner (the emblem, vertical divider, and text are still drawn/
rendered on top, so this asset is a BACKGROUND field only -- no text, no icon,
no divider baked in).

Mirrors timeline/generate_ribbon_variants.py's approach: call
`client.images.generate(model="gpt-image-2")`, then key/crop the result into a
committed asset the compositor just pastes. Differences: the banner is an
opaque solid field (no white-keying to transparency needed), and gpt-image-2's
fixed output sizes (1536x1024 etc.) don't match the banner's wide 6.6:1 strip,
so the square render is COVER-CROPPED to the banner bbox aspect keeping the
BOTTOM band (where the corner ribbon lives) and resized to the exact bbox px.

One asset per accent color (the band color is accent-driven -- see
composite_tree._band_color); generate the ones you want and commit them:

  python3 generate_banner_asset.py --color navy
  python3 generate_banner_asset.py --color navy,emerald,burgundy,charcoal
"""
import argparse
import base64
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import get_endpoint, load_api_key  # noqa: E402

import tree_geometry as tg  # noqa: E402

ASSETS_DIR = Path(__file__).parent / "assets"
IMAGE_MODEL = "gpt-image-2"
GEN_SIZE = "1536x1024"          # a supported gpt-image-2 size; cover-cropped below
_GOLD_HEX = "#d6b25f"           # light gold, matches composite_tree._GOLD
#: how strongly the gold flourish reads. gpt-image-2 draws bright, prominent
#: lines no matter how the prompt is worded, so the finished asset is blended
#: toward the flat band color: the field is already ~band so stays put, while
#: the gold lines get pulled this fraction of the way toward the band color
#: (lower = fainter, more of a subtle watermark).
_GOLD_OPACITY_DEFAULT = 0.42

#: The banner design in the SAME 8 colors as the comparison template's assets
#: (template/comparison/assets/banner_*__<color>.png). Each value is the deep
#: solid field color that gpt-image-2 fills and that the gold flourish is muted
#: toward -- dark enough for the gold heading + white body text to read on it.
#: navy is the already-approved banner_navy.png color.
BANNER_COLORS = {
    "navy": (20, 49, 86),
    "burgundy": (102, 24, 48),
    "charcoal": (43, 46, 51),
    "forest": (22, 60, 40),
    "bronze": (74, 50, 26),
    "plum": (74, 32, 58),
    "rust": (120, 44, 20),
    "teal": (13, 74, 78),
}


def _band_rgb(color_name: str) -> tuple:
    return BANNER_COLORS[color_name]


def _hex(rgb: tuple) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def banner_box_px() -> tuple[int, int]:
    """The banner_bg box in pixels -- the exact size the committed asset is
    saved at, so composite_tree pastes it 1:1 (the user asked to size the
    asset from the bbox)."""
    boxes = tg.generate_tree_layout([2, 2, 3])
    r = {b["role"]: b for b in boxes}
    ymin, xmin, ymax, xmax = r["banner_bg"]["box_2d"]
    w = round((xmax - xmin) / 1000 * tg.DEFAULT_W)
    h = round((ymax - ymin) / 1000 * tg.DEFAULT_H)
    return w, h


def build_prompt(color_name: str) -> str:
    band_hex = _hex(_band_rgb(color_name))
    return f"""A wide horizontal decorative banner panel for a corporate infographic,
filling the ENTIRE image canvas edge to edge with a single flat solid deep
{color_name} color (exactly {band_hex}) -- a clean, uniform colored field with
NO gradient and NO vignette.

The ONLY decoration is a small set of THREE or FOUR very thin, delicate,
FAINT light-gold ({_GOLD_HEX}) wavy hairlines -- smooth, parallel curves at
LOW opacity, a subtle barely-there watermark, never bright or bold -- forming
a SMALL, COMPACT flourish that COMPLETELY FILLS the extreme BOTTOM-RIGHT
CORNER of the panel. The lines run CLOSE TOGETHER, nested and parallel with
only small even gaps between them (like a few contour lines following one
another), NOT spread out. They must FILL the corner solidly: the lowest lines
sweep DOWN and run ALONG the very BOTTOM edge all the way into the
bottom-right corner and up the RIGHT edge, so the whole corner is packed with
the nested lines and there is NO empty bare triangular gap of plain color left
in the bottom-right corner, beneath the lines, or between the lowest line and
the corner. Keep the flourish confined to just the right ONE-EIGHTH of the
width, tapering out quickly toward the left. The entire rest of the panel --
the whole left seven-eighths and the vertical center -- is plain solid
{color_name} with NOTHING on it.

The ENTIRE LEFT three-quarters of the panel -- and its whole vertical center --
stay completely plain, clean, uniform solid {color_name} with absolutely
nothing drawn on them (that space is reserved for a logo and text added later).

Style: flat modern vector illustration, crisp edges, absolutely NO text, NO
letters, NO numbers, NO logo, NO icons, NO circles, NO borders or frame -- just
the solid {color_name} field and the small faint gold wavy flourish confined to
the bottom-right corner.
"""


def _cover_crop_bottom(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Scale to cover target_w x target_h, then crop the BOTTOM band (keeps the
    bottom-right ribbon motif) and resize to exactly the target size."""
    sw, sh = img.size
    scale = max(target_w / sw, target_h / sh)
    rw, rh = max(1, round(sw * scale)), max(1, round(sh * scale))
    img = img.resize((rw, rh), Image.LANCZOS)
    left = (rw - target_w) // 2
    top = rh - target_h                     # keep the bottom band
    return img.crop((left, top, left + target_w, top + target_h))


def _mute_gold(asset: Image.Image, color_name: str, opacity: float) -> Image.Image:
    """Blend the asset toward the flat band color: the navy field is already
    ~band so is essentially unchanged, while the bright gold flourish is pulled
    (1 - opacity) of the way toward navy -- the reliable "make the gold fainter"
    knob, since gpt-image-2 ignores 'faint'/'low opacity' in the prompt."""
    band = Image.new("RGB", asset.size, _band_rgb(color_name))
    return Image.blend(band, asset.convert("RGB"), max(0.0, min(1.0, opacity)))


def generate_banner(color_name: str, raw_path: Path | None = None,
                    gold_opacity: float = _GOLD_OPACITY_DEFAULT) -> Path:
    from openai import OpenAI

    assert color_name in BANNER_COLORS, f"unknown color {color_name!r} (have {list(BANNER_COLORS)})"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tw, th = banner_box_px()

    if raw_path and raw_path.exists():
        print(f"[gen] {color_name}: reusing raw {raw_path}")
        raw = Image.open(raw_path).convert("RGB")
    else:
        client = OpenAI(base_url=get_endpoint(), api_key="Bearer " + load_api_key(), timeout=180)
        print(f"[gen] {color_name}: calling {IMAGE_MODEL} ...")
        t0 = time.time()
        resp = client.images.generate(model=IMAGE_MODEL, prompt=build_prompt(color_name), size=GEN_SIZE)
        raw_bytes = base64.b64decode(resp.data[0].b64_json)
        raw_out = ASSETS_DIR / f"banner_{color_name}_raw.png"
        raw_out.write_bytes(raw_bytes)
        print(f"[gen] {color_name}: saved raw {raw_out} in {time.time() - t0:.1f}s")
        raw = Image.open(raw_out).convert("RGB")

    asset = _cover_crop_bottom(raw, tw, th)
    asset = _mute_gold(asset, color_name, gold_opacity)
    out = ASSETS_DIR / f"banner_{color_name}.png"
    asset.save(out)
    print(f"[gen] {color_name}: saved {out}  ({tw}x{th}, gold_opacity={gold_opacity})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", default="navy",
                     help="one color, a comma-separated list, or 'all'. "
                          f"choices: {', '.join(BANNER_COLORS)}")
    ap.add_argument("--raw", type=Path, default=None,
                     help="reuse an already-downloaded raw gpt-image-2 png instead of "
                          "calling the API again (single --color only)")
    ap.add_argument("--gold-opacity", type=float, default=_GOLD_OPACITY_DEFAULT,
                     help="how strongly the gold flourish reads (0..1, lower = fainter). "
                          "Re-mutes from the cached raw png with --raw, no new API call.")
    args = ap.parse_args()
    colors = (list(BANNER_COLORS) if args.color.strip() == "all"
              else [c.strip() for c in args.color.split(",") if c.strip()])
    for c in colors:
        generate_banner(c, raw_path=args.raw if len(colors) == 1 else None,
                        gold_opacity=args.gold_opacity)


if __name__ == "__main__":
    main()
