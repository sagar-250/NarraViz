"""
standalone_gated_schnell_icons.py
==================================
Self-contained (single file, no project imports) gated-attention pipeline on
FLUX.1-schnell for PARALLEL icon generation: N icons placed on a grid canvas
and generated in ONE forward pass, each confined to its own cell via a
per-region additive attention bias (+ optional RePaint-style latent freeze).

Copy this one file to a cloud GPU box and run it directly.

Install (once, on the GPU box):
    pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
    pip install diffusers>=0.31 transformers accelerate sentencepiece pillow numpy

Usage:
    python standalone_gated_schnell_icons.py \
        --icons icons.json --out outputs/icons --mode bettermask --steps 4

    icons.json: either a flat list of subjects
        ["rocket ship", "gear cog", "shield with checkmark"]
    or a list of {"name": ..., "prompt": ...} to fully control the prompt:
        [{"name": "rocket", "prompt": "a rocket ship, flat navy vector icon"}]

    With no --icons given, a small built-in example set is used so the script
    runs out of the box as a smoke test.

Output (in --out):
    grid_icons.png            the full generated grid (debug)
    cell_00_<name>.png        raw crop of each cell
    icon_00_<name>.png        keyed (white->transparent), trimmed, RGBA icon

MODES (--mode), mirroring the project's exp3_grid findings on schnell:
    bettermask (default) : gated attention + a feathered latent-freeze mask over
                            NEARLY the full cell (icon is centered by attention,
                            not hard-clamped/cropped by the mask).
    nomask                : gated attention only, no latent freeze at all.
    boundary              : latent freeze only on a thin frame at each cell's
                            edge (--boundary-px wide); the interior is fully
                            free so icons are never clipped by a box.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from diffusers import FluxPipeline
from diffusers.models.attention_dispatch import attention_backend

MODEL_ID_DEFAULT = "black-forest-labs/FLUX.1-schnell"

ICON_STYLE_SUFFIX = (
    "standalone object icon, small and fully contained within the frame with a wide empty white "
    "margin on all four sides not touching or crossing any edge, clean professional semi-flat "
    "vector illustration, bold contour with approximately 10px minimum stroke width at 448x448, "
    "readable when resized down to about 50-130px, filled with bold high-contrast colors "
    "appropriate to the object -- each distinct part in its own vivid, clearly distinguishable color "
    "(not a single flat color, not muted or pastel or washed-out tones, and not neon, fluorescent, "
    "or artificial cartoony colors), combined "
    "with clear internal details, like a polished infographic icon set, empty outline and not a "
    "featureless silhouette, at least three visible structural details, consistent rounded "
    "geometry, simple high-contrast design, plain solid white background for transparent "
    "compositing, no delicate hairlines, no thin 1-3px strokes, absolutely no circle, disc, ring, "
    "badge, background shape, or enclosing container around the object, no rectangular container, "
    "no text except when the requested symbol inherently requires one, no letters, no numbers, "
    "centered, one complete finished icon on a plain white background"
)
POOLED_PROMPT_DEFAULT = (
    "clean minimalist vivid high-contrast multi-color infographic icon set, semi-flat vector icons, "
    "plain solid white background"
)
BACKGROUND_PROMPT_DEFAULT = (
    "a completely empty clean white backdrop, one flat uniform sheet of pure bright white paper, "
    "wide open blank whitespace filling everything, calm minimal empty canvas with lots of clear "
    "white space"
)
DEFAULT_ICONS = ["rocket ship", "gear cog", "shield with checkmark", "lightbulb idea", "cloud upload"]


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# --------------------------------------------------------------------------- #
#  Gated-attention config + region geometry                                   #
# --------------------------------------------------------------------------- #
@dataclass
class GateConfig:
    floor: float = 6.0                     # additive-logit penalty far from a region's box
    tau_cells: float = 1.2                 # decay width outside the box, in 16px latent cells
    dilate_cells: float = 1.0              # grow each box outward before computing membership
    falloff: str = "poisson"               # poisson | gaussian | linear | hard
    cross_region_text_bias: float = -1.0e4  # hard-block one icon's prompt from another's tokens
    bg_proportional: bool = True            # background = partition-of-unity complement of icons
    image_image_gate: float = 8.0           # confine in-icon image cells from attending outside


@dataclass
class Region:
    name: str
    prompt: str
    box: tuple[int, int, int, int] | None   # pixel box; None = global (background)
    is_background: bool = False
    tok_start: int = -1
    tok_end: int = -1


def grid_shape(width: int, height: int, cell_px: int = 16) -> tuple[int, int]:
    """(n_rows, n_cols) of the packed FLUX image-token grid (1 token = 16x16 px)."""
    return height // cell_px, width // cell_px


def region_membership(box, n_rows: int, n_cols: int, width: int, height: int,
                      cfg: GateConfig) -> np.ndarray:
    """w_r(cell) in [0,1], row-major: 1 inside box, Poisson/gaussian/linear/hard decay outside."""
    cw, ch = width / n_cols, height / n_rows
    x0, y0, x1, y1 = box
    cx0, cx1 = x0 / cw - cfg.dilate_cells, x1 / cw + cfg.dilate_cells
    cy0, cy1 = y0 / ch - cfg.dilate_cells, y1 / ch + cfg.dilate_cells
    colc, rowc = np.arange(n_cols) + 0.5, np.arange(n_rows) + 0.5
    dx = np.maximum.reduce([cx0 - colc, colc - cx1, np.zeros_like(colc)])
    dy = np.maximum.reduce([cy0 - rowc, rowc - cy1, np.zeros_like(rowc)])
    d = np.sqrt(dx[None, :] ** 2 + dy[:, None] ** 2)
    tau = max(cfg.tau_cells, 1e-6)
    if cfg.falloff == "poisson":
        w = np.exp(-d / tau)
    elif cfg.falloff == "gaussian":
        w = np.exp(-((d / tau) ** 2))
    elif cfg.falloff == "linear":
        w = np.clip(1.0 - d / tau, 0.0, 1.0)
    elif cfg.falloff == "hard":
        w = np.where(d <= 1e-9, 1.0, 0.0)
    else:
        raise ValueError(f"unknown falloff {cfg.falloff!r}")
    w = np.where(d <= 1e-9, 1.0, w)
    return w.reshape(-1).astype(np.float32)


def build_attention_bias(regions: list[Region], n_img_tokens: int, n_rows: int, n_cols: int,
                         width: int, height: int, cfg: GateConfig,
                         device, dtype) -> torch.Tensor:
    """(1,1,S,S) additive attention bias over [text_tokens, image_tokens]."""
    L_txt = max(r.tok_end for r in regions)
    S = L_txt + n_img_tokens
    bias = torch.zeros((S, S), device=device, dtype=torch.float32)
    img0 = L_txt

    region_id = torch.full((L_txt,), -1, dtype=torch.long, device=device)
    for ri, r in enumerate(regions):
        region_id[r.tok_start:r.tok_end] = ri
    same = region_id[:, None] == region_id[None, :]
    bias[:L_txt, :L_txt] = torch.where(same, 0.0, float(cfg.cross_region_text_bias))

    icon_w: list[torch.Tensor] = []
    for r in regions:
        if r.is_background or r.box is None:
            continue
        w = torch.from_numpy(region_membership(r.box, n_rows, n_cols, width, height, cfg)).to(device)
        icon_w.append(w)
        P = cfg.floor * (1.0 - w)
        bias[r.tok_start:r.tok_end, img0:img0 + n_img_tokens] -= P[None, :]
        bias[img0:img0 + n_img_tokens, r.tok_start:r.tok_end] -= P[:, None]

    bg = next((r for r in regions if r.is_background), None)
    if bg is not None and cfg.bg_proportional and icon_w:
        max_w = torch.zeros(n_img_tokens, device=device)
        for w in icon_w:
            max_w = torch.maximum(max_w, w)
        P_bg = cfg.floor * max_w
        bias[img0:img0 + n_img_tokens, bg.tok_start:bg.tok_end] -= P_bg[:, None]

    if cfg.image_image_gate > 0 and icon_w:
        ii = bias[img0:img0 + n_img_tokens, img0:img0 + n_img_tokens]
        for w in icon_w:
            ii -= cfg.image_image_gate * torch.outer(w, 1.0 - w)

    return bias.to(dtype)[None, None]


def feather_weight(boxes, n_rows: int, n_cols: int, W: int, H: int, feather_px: float) -> torch.Tensor:
    """Soft [0,1] per-token weight: ~1 inside `boxes`, feathered outside. Used as the RePaint
    PRESERVE weight (1 - this = regenerate weight)."""
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for (x0, y0, x1, y1) in boxes:
        d.rectangle([x0, y0, x1, y1], fill=255)
    if feather_px > 0:
        m = m.filter(ImageFilter.GaussianBlur(float(feather_px)))
    m = m.resize((n_cols, n_rows), Image.BILINEAR)
    return torch.from_numpy(np.asarray(m, dtype=np.float32) / 255.0).reshape(-1)


# --------------------------------------------------------------------------- #
#  FLUX.1-schnell: load, encode, gated generate                               #
# --------------------------------------------------------------------------- #
def load_flux1(model_id: str, dtype: torch.dtype = torch.bfloat16) -> FluxPipeline:
    pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype).to("cuda")
    pipe.set_progress_bar_config(leave=False)
    return pipe


@torch.no_grad()
def _t5_tokens(pipe: FluxPipeline, prompt: str, device, max_len: int = 128) -> torch.Tensor:
    tok = pipe.tokenizer_2(prompt, padding=False, truncation=True, max_length=max_len,
                           return_tensors="pt")
    ids = tok.input_ids.to(device)
    emb = pipe.text_encoder_2(ids, output_hidden_states=False)[0]
    return emb[0].to(pipe.transformer.dtype)


@torch.no_grad()
def _clip_pooled(pipe: FluxPipeline, prompt: str, device) -> torch.Tensor:
    tok = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True,
                         return_tensors="pt")
    out = pipe.text_encoder(tok.input_ids.to(device), output_hidden_states=False)
    return out.pooler_output.to(pipe.transformer.dtype)


@torch.no_grad()
def encode_regions(pipe: FluxPipeline, regions: list[Region], device, max_len: int = 128) -> torch.Tensor:
    embeds, cursor = [], 0
    for r in regions:
        e = _t5_tokens(pipe, r.prompt, device, max_len)
        n = int(e.shape[0])
        r.tok_start, r.tok_end = cursor, cursor + n
        cursor += n
        embeds.append(e)
    return torch.cat(embeds, dim=0)[None]


@torch.no_grad()
def encode_to_packed_latent(pipe: FluxPipeline, img: Image.Image, W: int, H: int) -> torch.Tensor:
    device = pipe._execution_device
    t = pipe.image_processor.preprocess(img, height=H, width=W).to(device, pipe.vae.dtype)
    lat = pipe.vae.encode(t).latent_dist.mode()
    lat = (lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    b, c, h, w = lat.shape
    return pipe._pack_latents(lat, b, c, h, w).to(pipe.transformer.dtype)


def make_freeze_callback(x0_packed: torch.Tensor, preserve_w: torch.Tensor,
                         generator: torch.Generator, num_steps: int):
    """Re-assert x0 (weighted by preserve_w in [0,1] per image token) every denoising step."""
    w = preserve_w.float().reshape(1, -1, 1)
    def cb(pipe, i, t, kw):
        latents = kw["latents"]
        sig = pipe.scheduler.sigmas
        sigma = sig[i + 1] if (i + 1) < len(sig) else sig[-1]
        noise = torch.randn(latents.shape, generator=generator, device=latents.device,
                            dtype=latents.dtype)
        known = (1.0 - sigma) * x0_packed.to(latents.dtype) + sigma * noise
        ww = w.to(latents.device, latents.dtype)
        kw["latents"] = (1.0 - ww) * latents + ww * known
        return kw
    return cb


@torch.no_grad()
def generate_gated(pipe: FluxPipeline, regions: list[Region], gate: GateConfig,
                   W: int, H: int, steps: int, seed: int, pooled_prompt: str,
                   guidance: float = 0.0,
                   freeze: tuple[torch.Tensor, torch.Tensor] | None = None) -> Image.Image:
    device = pipe._execution_device
    prompt_embeds = encode_regions(pipe, regions, device)
    pooled = _clip_pooled(pipe, pooled_prompt, device).to(prompt_embeds.dtype)
    n_rows, n_cols = grid_shape(W, H)
    n_img = n_rows * n_cols

    bias = build_attention_bias(regions, n_img, n_rows, n_cols, W, H, gate, device,
                                prompt_embeds.dtype)
    attn_kwargs = {"attention_mask": bias}

    gen = torch.Generator(device).manual_seed(seed)
    cb = None
    if freeze is not None:
        x0, preserve_w = freeze
        cb = make_freeze_callback(x0, preserve_w.to(device), gen, steps)

    with attention_backend("native"):
        out = pipe(prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled, width=W, height=H,
                   num_inference_steps=steps, guidance_scale=guidance, generator=gen,
                   joint_attention_kwargs=attn_kwargs, callback_on_step_end=cb,
                   callback_on_step_end_tensor_inputs=["latents"])
    return out.images[0]


# --------------------------------------------------------------------------- #
#  Grid geometry + post-process (key white -> alpha, trim, save)              #
# --------------------------------------------------------------------------- #
def inset_boxes(n: int, cols: int, cell: int, frac: float, pitch: int | None = None):
    """Boxes of size `cell` inset by `frac`, placed on a `pitch`-spaced grid (pitch >= cell
    leaves a gutter between cells so any bleed-over lands in guaranteed dead space)."""
    pitch = cell if pitch is None else pitch
    m = int(cell * frac)
    out = []
    for i in range(n):
        r, c = divmod(i, cols)
        x0, y0 = c * pitch, r * pitch
        out.append((x0 + m, y0 + m, x0 + cell - m, y0 + cell - m))
    return out


def full_cells(n: int, cols: int, cell: int, pitch: int | None = None):
    pitch = cell if pitch is None else pitch
    out = []
    for i in range(n):
        r, c = divmod(i, cols)
        x0, y0 = c * pitch, r * pitch
        out.append((x0, y0, x0 + cell, y0 + cell))
    return out


def key_white(img: Image.Image, black_point: int = 235) -> Image.Image:
    rgb = np.asarray(img.convert("RGB"), np.float32)
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    alpha = np.clip((black_point - lum) / black_point, 0.0, 1.0) * 255.0
    return Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), "RGBA")


def trim(rgba: Image.Image) -> Image.Image | None:
    a = np.asarray(rgba)[:, :, 3]
    ys, xs = np.where(a > 20)
    if len(xs) == 0:
        return None
    return rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower())[:24]


def interior_ink_fraction(img: Image.Image, box, inset_frac: float = 0.09,
                          white_lum: float = 235.0) -> float:
    """Fraction of non-white pixels within `box`, inset slightly to skip the thin frozen
    edge that stays white even on a glitched cell. A real icon leaves plenty of negative
    (white) space in this interior; the observed 'dead cell' failure mode fills nearly all
    of it with one flat color."""
    x0, y0, x1, y1 = box
    ix, iy = int((x1 - x0) * inset_frac), int((y1 - y0) * inset_frac)
    arr = np.asarray(img.crop((x0 + ix, y0 + iy, x1 - ix, y1 - iy)).convert("RGB"), np.float32)
    lum = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    return float((lum < white_lum).mean())


def bbox_fill_ratio(img: Image.Image, box, inset_frac: float = 0.09,
                    white_lum: float = 235.0) -> float:
    """Ink-pixel fraction within the ink mask's OWN bounding box. Real icons have irregular
    silhouettes (concavities, holes, thin protrusions) and stay well below 1; the observed
    'blob' failure mode -- a flat rectangle-ish fill that doesn't reach full-cell coverage --
    fills almost all of its own bounding box instead."""
    x0, y0, x1, y1 = box
    ix, iy = int((x1 - x0) * inset_frac), int((y1 - y0) * inset_frac)
    arr = np.asarray(img.crop((x0 + ix, y0 + iy, x1 - ix, y1 - iy)).convert("RGB"), np.float32)
    lum = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    ink = lum < white_lum
    ys, xs = np.where(ink)
    if len(xs) == 0:
        return 0.0
    bbox_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
    return float(ink.sum() / bbox_area)


def is_glitched_cell(img: Image.Image, box, inset_frac: float = 0.09, white_lum: float = 235.0,
                     coverage_thresh: float = 0.6, bbox_fill_thresh: float = 0.9,
                     empty_thresh: float = 0.02) -> bool:
    """Three independent failure signatures observed: (a) near-total cell coverage (flat
    fill), (b) a solid blob that fills almost all of its own bounding box (doesn't need to
    cover the whole cell to still be a non-icon flat shape), or (c) the region rendered
    essentially nothing (icon failed to materialize at all). Any one flags a retry."""
    cov = interior_ink_fraction(img, box, inset_frac, white_lum)
    if cov > coverage_thresh or cov < empty_thresh:
        return True
    return bbox_fill_ratio(img, box, inset_frac, white_lum) > bbox_fill_thresh


# --------------------------------------------------------------------------- #
#  main                                                                        #
# --------------------------------------------------------------------------- #
def load_icon_specs(path: str | None) -> list[tuple[str, str]]:
    """-> list of (name, subject). If a JSON entry only has a subject string, name=subject."""
    if path is None:
        return [(s, s) for s in DEFAULT_ICONS]
    raw = json.loads(Path(path).read_text())
    specs = []
    for entry in raw:
        if isinstance(entry, str):
            specs.append((entry, entry))
        else:
            specs.append((entry.get("name", entry["prompt"]), entry.get("prompt", entry.get("name"))))
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--icons", default=None, help="JSON file: [\"subject\", ...] or "
                    "[{\"name\":..,\"prompt\":..}, ...]. Default: small built-in example set.")
    ap.add_argument("--out", default="outputs/schnell_icons")
    ap.add_argument("--model-id", default=MODEL_ID_DEFAULT)
    ap.add_argument("--mode", choices=["bettermask", "nomask", "boundary"], default="bettermask")
    ap.add_argument("--cell", type=int, default=448, help="grid cell size in px (keep canvas %16==0)")
    ap.add_argument("--gutter", type=int, default=32,
                    help="blank px inserted BETWEEN cells (keep %16==0). This gutter falls "
                    "outside every region's box, so the latent-freeze forces it toward pure "
                    "white and the attention gate blocks it too -- it's guaranteed dead space "
                    "an overflowing icon can bleed into instead of visibly clipping at the "
                    "hard per-cell crop line.")
    ap.add_argument("--attn-margin", type=float, default=0.19,
                    help="inset fraction for each icon's ATTENTION box")
    ap.add_argument("--mask-margin", type=float, default=0.07,
                    help="mode=bettermask: inset fraction for the latent-freeze box (near-full-cell)")
    ap.add_argument("--boundary-px", type=int, default=10,
                    help="mode=boundary: width of the frozen frame at each cell edge")
    ap.add_argument("--feather", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--image-image-gate", type=float, default=8.0)
    ap.add_argument("--icon-style", default=ICON_STYLE_SUFFIX)
    ap.add_argument("--pooled-prompt", default=POOLED_PROMPT_DEFAULT)
    ap.add_argument("--no-background", action="store_true",
                    help="skip the global whitespace background region")
    ap.add_argument("--background-prompt", default=BACKGROUND_PROMPT_DEFAULT)
    ap.add_argument("--max-retries", type=int, default=3,
                    help="on a glitched (flat-fill) cell, regenerate the WHOLE grid with a new "
                    "seed and splice in just the now-clean cells, up to this many times")
    ap.add_argument("--retry-seed-stride", type=int, default=97531,
                    help="seed offset added per retry attempt (attempt * stride)")
    ap.add_argument("--no-retry", action="store_true", help="disable glitch-detection/retry")
    ap.add_argument("--glitch-inset-frac", type=float, default=0.09,
                    help="inset fraction skipped before measuring interior ink coverage "
                    "(skips the thin frozen edge, which stays white even on a glitched cell)")
    ap.add_argument("--glitch-coverage-thresh", type=float, default=0.6,
                    help="interior non-white pixel fraction above this is flagged as a "
                    "flat-fill glitch (real icons stay well below this; observed glitches "
                    "run 0.86-0.93 vs 0.14-0.41 for normal icons)")
    ap.add_argument("--glitch-bbox-fill-thresh", type=float, default=0.9,
                    help="ink fill-ratio within the ink mask's own bounding box above this is "
                    "flagged as a solid-blob glitch (real icons run 0.29-0.78; observed blob "
                    "glitches run 0.98-1.0), catches blobs too small to trip the coverage check")
    ap.add_argument("--glitch-empty-thresh", type=float, default=0.02,
                    help="interior non-white pixel fraction below this is flagged as a "
                    "blank/missing-icon glitch (the region failed to render anything)")
    args = ap.parse_args()

    OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
    specs = load_icon_specs(args.icons)
    n = len(specs)
    cols = math.ceil(math.sqrt(n)); rows = math.ceil(n / cols)
    pitch = args.cell + args.gutter
    W, H = cols * pitch - args.gutter, rows * pitch - args.gutter
    assert W % 16 == 0 and H % 16 == 0, "--cell/--gutter must keep the canvas divisible by 16"
    n_rows, n_cols = grid_shape(W, H)
    _log(f"{n} icons -> {rows}x{cols} grid, cell={args.cell}px, gutter={args.gutter}px, "
         f"canvas {W}x{H}, mode={args.mode}, steps={args.steps}")

    attn_boxes = inset_boxes(n, cols, args.cell, args.attn_margin, pitch)
    cells = full_cells(n, cols, args.cell, pitch)
    regions = [Region(name, f"{prompt}, {args.icon_style}", box)
              for (name, prompt), box in zip(specs, attn_boxes)]
    if not args.no_background:
        regions.append(Region("background", args.background_prompt, None, is_background=True))

    gate = GateConfig(image_image_gate=args.image_image_gate)

    _log(f"loading {args.model_id} (direct CUDA) ...")
    t = time.time(); pipe = load_flux1(args.model_id); load_s = time.time() - t
    _log(f"loaded in {load_s:.1f}s")

    freeze = None
    if args.mode != "nomask":
        if args.mode == "boundary":
            mask_boxes = inset_boxes(n, cols, args.cell, args.boundary_px / args.cell, pitch)
        else:  # bettermask
            mask_boxes = inset_boxes(n, cols, args.cell, args.mask_margin, pitch)
        regen_w = feather_weight(mask_boxes, n_rows, n_cols, W, H, args.feather)
        preserve_w = (1.0 - regen_w).clamp(0.0, 1.0)
        x0 = encode_to_packed_latent(pipe, Image.new("RGB", (W, H), (255, 255, 255)), W, H)
        freeze = (x0, preserve_w)

    t0 = time.time()
    grid_img = generate_gated(pipe, regions, gate, W, H, args.steps, args.seed,
                              args.pooled_prompt, freeze=freeze)
    gen_s = time.time() - t0
    grid_img.save(OUT / "grid_icons.png")
    _log(f"generated in {gen_s:.1f}s -> {OUT / 'grid_icons.png'}")

    bad = [i for i in range(n) if is_glitched_cell(grid_img, cells[i], args.glitch_inset_frac,
                                                   coverage_thresh=args.glitch_coverage_thresh,
                                                   bbox_fill_thresh=args.glitch_bbox_fill_thresh,
                                                   empty_thresh=args.glitch_empty_thresh)]
    retried: dict[int, int] = {}
    attempt = 0
    while bad and not args.no_retry and attempt < args.max_retries:
        attempt += 1
        retry_seed = args.seed + attempt * args.retry_seed_stride
        _log(f"retry {attempt}/{args.max_retries}: {len(bad)} glitched cell(s) "
             f"{[specs[i][0] for i in bad]} -> reseeding whole grid with seed={retry_seed}")
        t0 = time.time()
        retry_img = generate_gated(pipe, regions, gate, W, H, args.steps, retry_seed,
                                   args.pooled_prompt, freeze=freeze)
        _log(f"retry generated in {time.time() - t0:.1f}s")
        still_bad = []
        for i in bad:
            if is_glitched_cell(retry_img, cells[i], args.glitch_inset_frac,
                                coverage_thresh=args.glitch_coverage_thresh,
                                bbox_fill_thresh=args.glitch_bbox_fill_thresh,
                                empty_thresh=args.glitch_empty_thresh):
                still_bad.append(i)
            else:
                grid_img.paste(retry_img.crop(cells[i]), cells[i][:2])
                retried[i] = retry_seed
        bad = still_bad
    if retried:
        grid_img.save(OUT / "grid_icons.png")
        _log(f"patched {len(retried)} cell(s) from retries: "
             f"{ {specs[i][0]: s for i, s in retried.items()} }")
    if bad:
        _log(f"WARNING: {len(bad)} cell(s) still glitched after {attempt} retries: "
             f"{[specs[i][0] for i in bad]}")

    for i, (name, _) in enumerate(specs):
        crop = grid_img.crop(cells[i])
        crop.save(OUT / f"cell_{i:02d}_{slug(name)}.png")
        icon = trim(key_white(crop))
        if icon is not None:
            icon.save(OUT / f"icon_{i:02d}_{slug(name)}.png")

    (OUT / "timing.json").write_text(json.dumps(
        {"mode": args.mode, "steps": args.steps, "load_s": round(load_s, 2),
         "gen_s": round(gen_s, 2), "n_icons": n, "retry_attempts": attempt,
         "retried_cells": {specs[i][0]: s for i, s in retried.items()},
         "still_glitched_cells": [specs[i][0] for i in bad]}, indent=2))
    _log(f"DONE -> {OUT}")


if __name__ == "__main__":
    main()
