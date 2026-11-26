"""Generate additional gradient-ribbon timeline assets (4/5/7-step variants of
ribbon_6step.png) via gpt-image-2 through the LLM proxy, so the timeline
template is no longer pinned to exactly 6 steps.

ribbon_6step.png was a hand-extracted crop of card_02.png (see
extract_ribbon_asset.py). There is no equivalent source card for other step
counts, so these variants are GENERATED whole-cloth with gpt-image-2, then
measured programmatically (there is no hand-typed pixel constant to re-measure
from -- the script measures its own output instead).

Design notes:

* We ask gpt-image-2 for the ribbon on a SOLID WHITE background, NOT with
  `background="transparent"`. On this proxy the transparent flag is silently
  ignored: the model returns a plain RGB image and fakes transparency by
  painting a gray checkerboard, whose light cells are nearly the same shade as
  the ribbon's own white circle interiors and whose blended fade-tail bakes in
  a torn, checker-textured edge. Keying against a real solid-white background
  instead is the exact, proven approach extract_ribbon_asset.py uses for
  card_02 (just white here instead of card_02's cream page tint): distance from
  white gives a clean soft alpha with a smooth tail fade and no torn edge.

* The prompt asks for SMALL circles spanning the FULL width edge-to-edge (a
  lower step count must not cluster a few big circles in the middle -- the
  template's text columns sit under the circles and need to span the whole
  card). The asset is then pasted at its native size and position, so whatever
  full-width spacing the model drew is preserved; only the vertical paste
  offset is computed so the circle row lands at the shared CIRCLE_CY_PX.

* Circle detection can't rely on the white interiors being watertight holes:
  gpt-image-2's rings sometimes have a hairline gap (or the numbered badge
  overlaps the ring), which lets an exterior flood-fill leak into the interior.
  So the colored ink mask is DILATED a few px to seal those gaps before the
  flood -- then every interior reads as a properly enclosed region and all n
  circles are found. The true (undilated) white-disc radius is then recovered
  by a radial scan out from each detected center.

  python3 generate_ribbon_variants.py --steps 4,5,7
  python3 generate_ribbon_variants.py --steps 4 --raw assets/ribbon_4step_raw.png
"""
import argparse
import colorsys
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from llm_client import get_endpoint, load_api_key  # noqa: E402

import ribbon_asset as RA  # noqa: E402

ASSETS_DIR = Path(__file__).parent / "assets"
IMAGE_MODEL = "gpt-image-2"
GEN_SIZE = "1536x1024"          # matches RA.SRC_W/SRC_H -- no x-rescaling needed

#: 6 flat colors sampled from ribbon_6step.png's own rings/badges (navy ->
#: blue -> teal -> coral -> orange -> gold), used as gradient anchors so the
#: new step counts read as the same palette family rather than a fresh one.
ANCHOR_COLORS = ["#0a2f56", "#1a6fb8", "#1f9aa8", "#e8636f", "#f2803a", "#f0ac2e"]

# --- alpha keying (distance from the generated white background) ---
#: L1 distance from WHITE_BG below which a pixel is background (nothing).
FLOOR_T = 30.0
#: L1 at which a pixel is FULLY inked; between FLOOR_T and this alpha ramps,
#: which is what keeps the ribbon's left-end tail a soft fade.
SOFT_T = 90.0
#: gpt-image-2's "white" background measures ~251, with a faint vignette.
WHITE_BG = (251, 252, 252)
#: px the colored-ink mask is dilated to seal hairline ring gaps before the
#: exterior flood (see module docstring). Odd, for PIL's MaxFilter.
SEAL_DILATE_PX = 5
MIN_CIRCLE_AREA = 1500          # drop badge/numeral/chevron holes
#: min component area kept when pruning speckle -- well below a badge (~1-2k px)
#: and well above vignette specks
MIN_KEEP_AREA = 150


def _hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(c))) for c in rgb)


def _hsv_lerp(c0_hex: str, c1_hex: str, t: float) -> str:
    """Interpolate two hex colors in HSV, rotating hue the short way, so a
    gradient between e.g. teal and coral passes through a vivid purple
    instead of RGB-lerp's muddy gray midpoint."""
    h0, s0, v0 = colorsys.rgb_to_hsv(*(x / 255 for x in _hex_to_rgb(c0_hex)))
    h1, s1, v1 = colorsys.rgb_to_hsv(*(x / 255 for x in _hex_to_rgb(c1_hex)))
    d = h1 - h0
    if d > 0.5:
        d -= 1.0
    elif d < -0.5:
        d += 1.0
    h, s, v = (h0 + d * t) % 1.0, s0 + (s1 - s0) * t, v0 + (v1 - v0) * t
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return _rgb_to_hex((r * 255, g * 255, b * 255))


def gradient_colors(n: int, anchors: list = ANCHOR_COLORS) -> list:
    """n evenly-spaced colors along the fixed anchor gradient."""
    m = len(anchors) - 1
    out = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        pos = t * m
        lo = min(int(pos), m - 1)
        out.append(_hsv_lerp(anchors[lo], anchors[lo + 1], pos - lo))
    return out


def build_prompt(n: int) -> str:
    colors = gradient_colors(n)
    color_list = ", ".join(f"circle {i + 1} = {c}" for i, c in enumerate(colors))
    return f"""A flat vector-illustration horizontal ribbon-arrow process banner for a
business infographic, drawn on a plain solid pure-white (#FFFFFF) background
with nothing else on the canvas.

Composition (very important):
- The ribbon is ONE long continuous horizontal band that spans the ENTIRE
  width of the image, edge to edge. It starts at the far LEFT as a soft,
  low-opacity tapered tail fading up from the white background, becomes a
  solid colored band, and ends at the far RIGHT in a solid triangular
  arrowhead pointing right. Leave a small white margin (about 3% of the
  width) to the right of the arrowhead so it is never clipped.
- Sitting ON the band are exactly {n} SMALL white circles, evenly spaced
  across the whole width. Each circle's DIAMETER is only about one-ninth of
  the image width -- deliberately small, with LONG stretches of plain
  colored ribbon between neighboring circles. Do NOT make the circles large
  or crowded; the empty ribbon between them should be clearly longer than a
  circle is wide.
- First circle sits near the left end of the band, last circle near the
  right end just before the arrowhead.

Each circle:
 - a flat solid pure-WHITE disc, completely empty inside (no icon, no symbol,
   no texture, no shadow -- nothing drawn inside it)
 - outlined by a medium-thickness ring in one solid flat color
 - circles must NOT touch or overlap each other

Between each pair of neighboring circles, a small white chevron ">" arrow
sits on the ribbon, pointing right.

Above and slightly to the upper-left of each circle, overlapping its ring,
is one small solid-color round badge chip with a single bold white numeral,
counting 1, 2, ... {n} left to right.

Colors flow as ONE smooth continuous left-to-right gradient along the whole
ribbon; each circle's ring and its badge use this flat color:
{color_list}
Interpolate the band's spine color smoothly between neighboring circles.

Style: clean flat modern corporate vector illustration, crisp antialiased
edges, flat color per ring/badge (only the long spine blends between
colors), NO drop shadows, no outlines other than described, no text other
than the numerals, no photographic texture, solid white background.
"""


def generate_raw(n: int, out_path: Path) -> None:
    import base64
    import time
    from openai import OpenAI

    client = OpenAI(base_url=get_endpoint(), api_key="Bearer " + load_api_key(), timeout=180)
    prompt = build_prompt(n)
    print(f"[gen] n={n}: calling {IMAGE_MODEL} ...")
    t0 = time.time()
    resp = client.images.generate(model=IMAGE_MODEL, prompt=prompt, size=GEN_SIZE)
    b64 = resp.data[0].b64_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(b64))
    print(f"[gen] n={n}: saved {out_path} in {time.time() - t0:.1f}s")


def _l1_from_white(rgb: np.ndarray) -> np.ndarray:
    bg = np.array(WHITE_BG, dtype=np.int16)
    return np.abs(rgb.astype(np.int16) - bg).sum(axis=2)


def _label_components(mask: np.ndarray) -> list:
    """4-connected component labeling via BFS (no scipy in this environment)."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(mask)
    comps = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = True
        pix = []
        while q:
            y, x = q.popleft()
            pix.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        comps.append(pix)
    return comps


def _interior_radius(l1: np.ndarray, cx: float, cy: float, max_r: int) -> float:
    """Walk outward from a circle center along 16 rays until hitting ring ink;
    the interior (white-disc) radius is a low percentile of those hit
    distances -- robust to a badge notch or a ray that grazes the ring gap."""
    hits = []
    for k in range(16):
        ang = 2 * np.pi * k / 16
        dx, dy = np.cos(ang), np.sin(ang)
        for r in range(3, max_r):
            x, y = int(round(cx + dx * r)), int(round(cy + dy * r))
            if not (0 <= y < l1.shape[0] and 0 <= x < l1.shape[1]):
                break
            if l1[y, x] > FLOOR_T:          # hit the colored ring
                hits.append(r)
                break
    return float(np.percentile(hits, 25)) if hits else float(max_r)


def _find_circles(full_rgb: np.ndarray, n: int) -> list:
    """Detect the n circle centers + interior radii. See module docstring for
    why the ink mask is sealed by dilation before the enclosed-region flood."""
    l1 = _l1_from_white(full_rgb)
    h, w = l1.shape
    ink = Image.fromarray(np.where(l1 > FLOOR_T, 255, 0).astype(np.uint8), mode="L")
    ink_sealed = np.array(ink.filter(ImageFilter.MaxFilter(SEAL_DILATE_PX))) > 127

    floodable = ~ink_sealed
    flood = Image.fromarray(np.where(floodable, 255, 0).astype(np.uint8), mode="L").copy()
    for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if flood.getpixel(seed) == 255:
            ImageDraw.floodfill(flood, seed, 128, thresh=0)
    interior = floodable & (np.array(flood) != 128)

    cands = []
    for pix in _label_components(interior):
        area = len(pix)
        if area < MIN_CIRCLE_AREA:
            continue
        ys = np.array([p[0] for p in pix])
        xs = np.array([p[1] for p in pix])
        y0b, y1b, x0b, x1b = ys.min(), ys.max(), xs.min(), xs.max()
        bw, bh = int(x1b - x0b + 1), int(y1b - y0b + 1)
        if bw / bh < 0.6 or bw / bh > 1.6 or area / (bw * bh) <= 0.6:
            continue  # not circle-shaped (chevrons, numerals, artifacts)
        cx, cy = (x0b + x1b) / 2, (y0b + y1b) / 2
        cands.append(dict(area=area, cx=float(cx), cy=float(cy)))
    cands.sort(key=lambda c: -c["area"])
    if not cands:
        raise RuntimeError("no circle-shaped interiors found at all")
    max_area = cands[0]["area"]
    circles = sorted((c for c in cands if c["area"] > max_area * 0.4), key=lambda c: c["cx"])
    if len(circles) != n:
        raise RuntimeError(
            f"detected {len(circles)} circles, expected {n} "
            f"(candidate areas: {[c['area'] for c in cands[:n + 3]]}) -- inspect the "
            f"raw generation; the model may have miscounted circles, re-run to regenerate")
    for c in circles:
        c["r"] = _interior_radius(l1, c["cx"], c["cy"], max_r=int(w / n))
    return circles


def build_asset(raw_path: Path, n: int, out_path: Path, proof_path: Path, meta_path: Path) -> dict:
    full = np.array(Image.open(raw_path).convert("RGB"))
    h, w = full.shape[:2]
    circles = _find_circles(full, n)

    l1 = _l1_from_white(full)
    # soft ink key: smooth alpha ramp -> keeps the left tail a clean fade to white
    soft = np.clip((l1 - FLOOR_T) / (SOFT_T - FLOOR_T), 0.0, 1.0)

    # drop stray speckle / vignette: keep every connected artwork component
    # above a small area, dropping only tiny specks. NOT "largest component
    # only" -- a numbered badge can overlap its ring by just a thin sliver and
    # end up its own component, which largest-only would wrongly discard. This
    # runs BEFORE the disc stamp below: the circle interiors are near-white
    # (soft~0) and would be their own islands, so pruning first then stamping
    # guarantees the interiors survive (stamping last is also what
    # extract_ribbon_asset does, for the same reason).
    keep = np.zeros((h, w), dtype=bool)
    for comp in _label_components(soft > 0.05):
        if len(comp) >= MIN_KEEP_AREA:
            keep[np.array([p[0] for p in comp]), np.array([p[1] for p in comp])] = True
    soft *= keep

    # force each circle's interior fully opaque + pure white, right up to the
    # ring, so it's a clean paste target for our own generated icons regardless
    # of what the model drew inside -- and so no thin near-white moat between a
    # slightly-undersized disc and the ring keys transparent.
    rgb = full.copy()
    ys_grid, xs_grid = np.mgrid[0:h, 0:w]
    for c in circles:
        disc = (xs_grid - c["cx"]) ** 2 + (ys_grid - c["cy"]) ** 2 <= (c["r"] + 2) ** 2
        soft[disc] = 1.0
        rgb[disc] = (255, 255, 255)
    alpha = (soft * 255).round().astype(np.uint8)

    avg_r = float(np.mean([c["r"] for c in circles]))
    band_cy = float(np.mean([c["cy"] for c in circles]))
    y0 = max(0, int(band_cy - avg_r * 2.6))     # room for the badges above
    y1 = min(h, int(band_cy + avg_r * 1.6))

    band_rgb = rgb[y0:y1]
    band_alpha = alpha[y0:y1]
    asset = Image.fromarray(np.dstack([band_rgb, band_alpha]), mode="RGBA")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    asset.save(out_path)

    proof = Image.new("RGBA", asset.size, (128, 128, 128, 255))
    proof.alpha_composite(asset)
    proof.convert("RGB").save(proof_path)

    # icon_box_px = 2*r reproduces ribbon_6step's own ratio (ICON_BOX_PX 124 =
    # 2 * WHITEOUT_R_PX 62): an icon fitted with icon_fill's 25% margin fills
    # 75% of the disc radius.  band_y0 places the SCALED-1x asset so its circle
    # row lands on the canvas at RA.CIRCLE_CY_PX -- no rescale/recenter, so the
    # model's full-width spacing and uncropped arrow are preserved verbatim.
    meta = dict(
        n_steps=n, src_w=w, src_h=h,
        band_y0=int(round(RA.CIRCLE_CY_PX - (band_cy - y0))),
        band_h=int(band_alpha.shape[0]),
        circle_cx_px=[c["cx"] for c in circles],
        circle_r_px=avg_r,
        icon_box_px=round(avg_r * 2.0),
        icon_margin_frac=RA.ICON_MARGIN_FRAC,
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    opaque = int((band_alpha >= 250).sum())
    clear = int((band_alpha <= 5).sum())
    print(f"[asset] n={n}: saved {out_path}  {asset.size}  "
          f"r={avg_r:.0f} cx={[round(c['cx']) for c in circles]} "
          f"opaque={opaque} clear={clear} partial={band_alpha.size - opaque - clear}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="4,5,7", help="comma-separated step counts to (re)generate")
    ap.add_argument("--raw", type=Path, default=None,
                     help="skip the API call and post-process this raw PNG instead "
                          "(only valid with a single --steps value)")
    args = ap.parse_args()

    steps = [int(s) for s in args.steps.split(",") if s.strip()]
    if args.raw and len(steps) != 1:
        raise SystemExit("--raw requires exactly one value in --steps")

    for n in steps:
        raw_path = args.raw or (ASSETS_DIR / f"ribbon_{n}step_raw.png")
        if not args.raw:
            generate_raw(n, raw_path)
        build_asset(raw_path, n,
                     ASSETS_DIR / f"ribbon_{n}step.png",
                     ASSETS_DIR / f"ribbon_{n}step__on_gray.png",
                     ASSETS_DIR / f"ribbon_{n}step.json")


if __name__ == "__main__":
    main()
