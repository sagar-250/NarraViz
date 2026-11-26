"""One process, one Klein9B load, reused for both stages of a comparison
card: batched icon generation, then RePaint-style background-after-render
diffusion. Merges run_card_icons_batched.py + generate_bg_after_
render_klein.py -- the two-process version pays for the model weights twice
(~13s duplicate load) plus a second process's import cost (~7s) for no
reason, since nothing about the second stage's model actually depends on
the first stage having exited.

Also overlaps the CPU-only text render with the GPU-bound icon-generation
call: text only needs boxes_filled.json's positions/labels and an arbitrary
base image to draw onto, so it has zero dependency on icon pixel content.
Rendering text onto the blank white canvas FIRST (instead of after icon/
chart compositing, as the two-process version does) lets it run in a
background thread concurrently with the icon diffusion call, and the icons
get composited on top of that already-text-rendered canvas afterward --
safe because text bboxes and icon/chart bboxes never spatially overlap by
layout construction.

Background generation's freeze callback only needs to know WHERE content
will be, not the actual icon pixels: the final image always hard-composites
the true rendered canvas back over the content mask after diffusion (see
the Image.composite() call near the end), so whatever the freeze guided
against during diffusion never survives into the output anyway. That means
the mask/x0 fed into diffusion can be built from a placeholder canvas (text
+ charts + bbox geometry, no real icons) instead of waiting for icon
generation to finish -- so with --parallel-bg, background diffusion starts
immediately, concurrently with icon generation, each on its own loaded
`pipe` instance and its own CUDA stream (real concurrent GPU work, not just
concurrent Python threads sharing one stream). The real icons still get
composited in at the very end via the same hard-composite step, so final
output fidelity is unchanged.

  python generate_card_unified.py --card-id 2 --design confetti_sparkle --color navy
  python generate_card_unified.py --card-id 2 --design confetti_sparkle --color navy --parallel-bg
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter

COMPARISON_DIR = Path(__file__).parent
SCHNELL_DIR = COMPARISON_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
sys.path.insert(0, str(REPO_ROOT))
import composite_comparison  # noqa: E402
import render_text_comparison  # noqa: E402
import standalone_gated_klein_icons as K  # noqa: E402
from generate_background_klein import BASE, COLOR_WORDS, STYLES, build_prompt  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs, prompt_for  # noqa: E402
from run_card_icons_batched import DESC_OVERRIDES  # noqa: E402

W, H = 1536, 1024   # %16==0 both ways
ICON_GEN_RES = 448  # matches generate_icons_04_schnell.py's per-icon canvas
SEED = 42
WHITE = Image.new("RGB", (W, H), (255, 255, 255))


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _icon_scale_for_role(role: str) -> float:
    """Mirrors composite_comparison.place_plain_icon()'s per-role scale so the
    bbox mask covers the icon's true pasted size, not its nominal box_2d."""
    if role.startswith("stat_icon_"):
        return composite_comparison._STAT_ICON_SCALE
    if role.startswith("left_row_icon_") or role.startswith("right_row_icon_"):
        return composite_comparison._ROW_ICON_SCALE
    return composite_comparison._COL_ICON_SCALE  # col_left/col_right/vs_icon/banner_icon


def build_bbox_mask(boxes: list[dict], W: int, H: int, pad_px: int = 8) -> Image.Image:
    """'L' mask: 255 over the full rectangular extent of every content box
    (header/text/icon/marker/graph) from boxes_filled.json, not just its
    literal ink pixels -- so whitespace inside/around a text box, and the
    true paste size of a scaled-up icon, are frozen too instead of left open
    for background dust to settle into (the cause of the faded/hallucinated
    look over text)."""
    mask = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(mask)
    for b in boxes:
        role, btype = b["role"], b["type"]
        x0, y0, x1, y1 = composite_comparison._box_px(b["box_2d"], W, H)
        if btype == "icon":
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            dim = max(x1 - x0, y1 - y0) * _icon_scale_for_role(role)
            x0, y0, x1, y1 = cx - dim / 2, cy - dim / 2, cx + dim / 2, cy + dim / 2
        draw.rectangle([x0 - pad_px, y0 - pad_px, x1 + pad_px, y1 + pad_px], fill=255)
    return mask


def build_content_mask(img: Image.Image, boxes: list[dict], dilate_px: int = 6,
                        black_point: float = 235.0, bbox_pad_px: int = 8) -> Image.Image:
    """Full-res 'L' mask: ~255 wherever content should be frozen, ~0 over true
    blank margins. Union of (a) the bbox mask above -- covers whole content
    regions, including inter-glyph whitespace and true icon paste size -- and
    (b) pixel-level non-white detection, dilated, to also catch procedural
    decorations with no box_2d entry (divider rules, VS spine, stat
    underlines, left-column spine)."""
    W, H = img.size
    bbox_mask = build_bbox_mask(boxes, W, H, bbox_pad_px)
    pixel_alpha = K.key_white(img, black_point=black_point).split()[-1]
    if dilate_px > 0:
        pixel_alpha = pixel_alpha.filter(ImageFilter.MaxFilter(2 * dilate_px + 1))
    return ImageChops.lighter(bbox_mask, pixel_alpha)


def token_preserve_weight(mask_full: Image.Image, n_rows: int, n_cols: int,
                           feather_px: int = 10) -> torch.Tensor:
    """Downsample a full-res content mask to the per-token grid used by the
    RePaint freeze callback, with extra feathering so the diffusion-time
    freeze is soft (final pixel-exact recovery of content happens separately
    via a hard composite, not via this weight)."""
    m = mask_full.filter(ImageFilter.GaussianBlur(feather_px)) if feather_px > 0 else mask_full
    m = m.resize((n_cols, n_rows), Image.BILINEAR)
    return torch.from_numpy(np.asarray(m, dtype=np.float32) / 255.0).reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--design", choices=list(STYLES), required=True)
    ap.add_argument("--color", choices=list(COLOR_WORDS), default="navy")
    ap.add_argument("--model-id", default=K.MODEL_ID_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--icon-steps", type=int, default=4)
    ap.add_argument("--bg-steps", type=int, default=4)
    ap.add_argument("--gen-res", type=int, default=ICON_GEN_RES,
                     help="per-icon square canvas size in px (must keep %%16==0)")
    ap.add_argument("--dilate-px", type=int, default=6)
    ap.add_argument("--bbox-pad-px", type=int, default=8)
    ap.add_argument("--feather-px", type=int, default=10)
    ap.add_argument("--out-icon-dir", type=Path, default=None)
    ap.add_argument("--parallel-bg", action="store_true",
                     help="run background diffusion concurrently with icon generation, on a "
                          "second loaded pipe + CUDA stream, using a bbox-only placeholder "
                          "canvas for the freeze mask instead of waiting for real icon pixels")
    args = ap.parse_args()
    assert args.gen_res % 16 == 0, "--gen-res must be %16==0 for VAE/latent packing"

    t_start = time.time()
    tag = f"{args.card_id:02d}"
    filled_path = COMPARISON_DIR / f"card_{tag}_comparison_boxes_filled.json"
    boxes = json.loads(filled_path.read_text())
    chart_paths = {f"graph_{k}": COMPARISON_DIR / f"card_{tag}_graph_{k}.png" for k in range(3)}
    icon_dir = args.out_icon_dir or (REPO_ROOT / "icons_klein9b_batched")
    icon_dir.mkdir(parents=True, exist_ok=True)

    jobs = load_icon_jobs(filled_path)
    jobs = [(role, DESC_OVERRIDES.get((tag, role), desc)) for role, desc in jobs]
    prompts = [prompt_for(role, desc) for role, desc in jobs]
    icon_generators = [torch.Generator("cuda").manual_seed(args.seed + i) for i in range(1, len(jobs) + 1)]
    prompt = build_prompt(args.design, args.color)

    white_bg_path = REPO_ROOT / "backgrounds" / "_blank_white.png"
    white_bg_path.parent.mkdir(parents=True, exist_ok=True)
    WHITE.save(white_bg_path)
    text_canvas_path = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_comparison_text_only.png"
    text_canvas_path.parent.mkdir(parents=True, exist_ok=True)

    if args.parallel_bg:
        _run_parallel_bg(args, tag, boxes, chart_paths, icon_dir, jobs, prompts, icon_generators,
                          prompt, white_bg_path, text_canvas_path, t_start)
    else:
        _run_serial(args, tag, boxes, chart_paths, icon_dir, jobs, prompts, icon_generators,
                    prompt, white_bg_path, text_canvas_path, t_start)


def _run_serial(args, tag, boxes, chart_paths, icon_dir, jobs, prompts, icon_generators,
                 prompt, white_bg_path, text_canvas_path, t_start) -> None:
    _log(f"loading {args.model_id} ...")
    t0 = time.time()
    pipe = K.load_klein(args.model_id)
    load_s = time.time() - t0
    _log(f"loaded in {load_s:.1f}s")

    # --- text render (CPU) overlapped with icon generation (GPU) in a
    # separate PROCESS, not a thread: the icon-gen loop is only 4 steps over
    # a small batch, so a large share of its wall time is Python-side
    # bookkeeping that holds the GIL, and a thread doing PIL/font work would
    # just take turns with it on the same lock instead of truly running
    # alongside it (measured: threaded overlap cost ~9.3s, same as running
    # the ~6s icon-gen and ~3s text-render back to back). A forked process
    # has its own GIL, so it genuinely runs on another core. Safe to fork
    # here despite CUDA already being initialized in this process, because
    # the child never touches torch/CUDA -- render_text_comparison is pure
    # PIL/font work. ---
    with ProcessPoolExecutor(max_workers=1) as pool:
        text_future = pool.submit(render_text_comparison.render_text_comparison,
                                   white_bg_path, filled_path_for(tag), text_canvas_path)

        t0 = time.time()
        icon_images = pipe(
            prompt=prompts,
            height=args.gen_res,
            width=args.gen_res,
            num_inference_steps=args.icon_steps,
            guidance_scale=0.0,
            generator=icon_generators,
        ).images
        icon_gen_s = time.time() - t0

        text_future.result()
    _log(f"icons generated in {icon_gen_s:.1f}s, text render overlapped underneath")

    for (role, desc), img in zip(jobs, icon_images):
        img.save(icon_dir / f"card_{tag}_{role}.png")
    _log(f"saved {len(jobs)} icons -> {icon_dir}")

    # --- composite icons/charts/dividers on top of the already-text-rendered
    # canvas (safe: text bboxes and icon/chart bboxes never overlap) ---
    blank_final = REPO_ROOT / f"card_{tag}_comparison_blank_canvas.png"
    composite_comparison.composite_comparison(boxes, text_canvas_path, chart_paths, icon_dir, tag,
                                               blank_final, draw_placeholders=False)
    canvas = Image.open(blank_final).convert("RGB")
    assert canvas.size == (W, H), f"canvas size {canvas.size} != {(W, H)}"

    # --- build preserve mask from the rendered content itself, then run
    # background diffusion frozen to it, reusing the SAME loaded pipe ---
    n_rows, n_cols = K.grid_shape(W, H)
    content_mask = build_content_mask(canvas, boxes, args.dilate_px, bbox_pad_px=args.bbox_pad_px)
    preserve_w = token_preserve_weight(content_mask, n_rows, n_cols, args.feather_px)
    regen_frac = 1.0 - float(preserve_w.mean())
    _log(f"preserve mask: {(1 - regen_frac) * 100:.1f}% of tokens frozen as content, "
         f"{regen_frac * 100:.1f}% free for background")
    _log(f"prompt: {prompt}")

    x0 = K.encode_to_packed_latent(pipe, canvas, W, H)
    bg_gen = torch.Generator("cuda").manual_seed(args.seed)
    cb = K.make_freeze_callback(x0, preserve_w.to(pipe._execution_device), bg_gen, args.bg_steps)

    t0 = time.time()
    out = pipe(prompt=prompt, width=W, height=H, num_inference_steps=args.bg_steps,
               guidance_scale=0.0, generator=bg_gen, callback_on_step_end=cb,
               callback_on_step_end_tensor_inputs=["latents"])
    bg_gen_s = time.time() - t0
    result = out.images[0]

    # --- hard-composite the ORIGINAL rendered pixels back over the content
    # mask -- the freeze callback only guided the diffusion away from this
    # area, it doesn't guarantee pixel-exact reconstruction of fine text at
    # 4 steps / 16px token granularity, so recover those pixels directly. ---
    seam_mask = content_mask.filter(ImageFilter.GaussianBlur(2))
    result = Image.composite(canvas, result, seam_mask)

    model_tag = "klein9b" if "9B" in args.model_id else "klein4b"
    final = REPO_ROOT / f"card_{tag}_comparison_final_bgafter_{model_tag}_{args.design}.png"
    result.save(final)
    total_s = time.time() - t_start
    _log(f"DONE load={load_s:.1f}s icon_gen={icon_gen_s:.1f}s bg_gen={bg_gen_s:.1f}s "
         f"total={total_s:.1f}s -> {final}")


def _run_parallel_bg(args, tag, boxes, chart_paths, icon_dir, jobs, prompts, icon_generators,
                      prompt, white_bg_path, text_canvas_path, t_start) -> None:
    filled_path = filled_path_for(tag)

    # --- load two model instances concurrently (loading is disk/GPU-transfer
    # bound and releases the GIL for long stretches, so this overlaps for
    # real -- same pattern already proven for the load/content-render
    # overlap). Each stage gets its own pipe so the two diffusion calls below
    # can run on independent CUDA streams instead of sharing one. ---
    def _load():
        t0 = time.time()
        p = K.load_klein(args.model_id)
        return p, time.time() - t0

    _log(f"loading two {args.model_id} instances concurrently ...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_icon, f_bg = pool.submit(_load), pool.submit(_load)
        pipe_icon, load_icon_s = f_icon.result()
        pipe_bg, load_bg_s = f_bg.result()
    load_s = time.time() - t0
    _log(f"loaded in {load_s:.1f}s (icon pipe {load_icon_s:.1f}s, bg pipe {load_bg_s:.1f}s)")

    # --- text render, then a PLACEHOLDER canvas (text + charts + dividers,
    # no real icons -- an empty icon dir means composite_comparison() just
    # skips pasting them) so the freeze mask/x0 can be built from bbox
    # geometry alone, without waiting for icon generation to finish. The
    # bbox mask covers icon regions by box_2d + scale regardless of whether
    # real pixels are there, and every OTHER masked element (dividers, VS
    # spine, underlines, markers, charts) is drawn by composite_comparison's
    # overlay independent of icons -- so this mask is equivalent to the one
    # built from the real canvas. ---
    render_text_comparison.render_text_comparison(white_bg_path, filled_path, text_canvas_path)
    empty_icon_dir = Path(tempfile.mkdtemp(prefix="no_icons_"))
    placeholder_path = REPO_ROOT / f"card_{tag}_comparison_placeholder_canvas.png"
    composite_comparison.composite_comparison(boxes, text_canvas_path, chart_paths, empty_icon_dir, tag,
                                               placeholder_path, draw_placeholders=False)
    shutil.rmtree(empty_icon_dir, ignore_errors=True)
    placeholder_canvas = Image.open(placeholder_path).convert("RGB")
    assert placeholder_canvas.size == (W, H), f"canvas size {placeholder_canvas.size} != {(W, H)}"

    n_rows, n_cols = K.grid_shape(W, H)
    content_mask = build_content_mask(placeholder_canvas, boxes, args.dilate_px, bbox_pad_px=args.bbox_pad_px)
    preserve_w = token_preserve_weight(content_mask, n_rows, n_cols, args.feather_px)
    regen_frac = 1.0 - float(preserve_w.mean())
    _log(f"preserve mask (from bbox-only placeholder): {(1 - regen_frac) * 100:.1f}% frozen, "
         f"{regen_frac * 100:.1f}% free for background")
    _log(f"prompt: {prompt}")

    x0 = K.encode_to_packed_latent(pipe_bg, placeholder_canvas, W, H)
    bg_gen = torch.Generator("cuda").manual_seed(args.seed)
    cb = K.make_freeze_callback(x0, preserve_w.to(pipe_bg._execution_device), bg_gen, args.bg_steps)

    # --- run icon generation and background diffusion concurrently, each on
    # its own pipe + CUDA stream so the GPU can genuinely interleave both
    # workloads' kernels instead of just taking turns on one stream. ---
    stream_icon = torch.cuda.Stream()
    stream_bg = torch.cuda.Stream()

    def _run_icon_gen():
        with torch.cuda.stream(stream_icon):
            images = pipe_icon(
                prompt=prompts, height=args.gen_res, width=args.gen_res,
                num_inference_steps=args.icon_steps, guidance_scale=0.0,
                generator=icon_generators,
            ).images
        stream_icon.synchronize()
        return images

    def _run_bg_gen():
        with torch.cuda.stream(stream_bg):
            out = pipe_bg(prompt=prompt, width=W, height=H, num_inference_steps=args.bg_steps,
                          guidance_scale=0.0, generator=bg_gen, callback_on_step_end=cb,
                          callback_on_step_end_tensor_inputs=["latents"])
        stream_bg.synchronize()
        return out.images[0]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_icon = pool.submit(_run_icon_gen)
        f_bg = pool.submit(_run_bg_gen)
        icon_images = f_icon.result()
        bg_result = f_bg.result()
    parallel_s = time.time() - t0
    _log(f"icon-gen + bg-diffuse ran concurrently in {parallel_s:.1f}s wall time")

    for (role, desc), img in zip(jobs, icon_images):
        img.save(icon_dir / f"card_{tag}_{role}.png")
    _log(f"saved {len(jobs)} icons -> {icon_dir}")

    # --- real final canvas (actual icons this time), then the same
    # hard-composite as the serial path -- this is what guarantees pixel-
    # exact content regardless of what the placeholder-driven diffusion did ---
    blank_final = REPO_ROOT / f"card_{tag}_comparison_blank_canvas.png"
    composite_comparison.composite_comparison(boxes, text_canvas_path, chart_paths, icon_dir, tag,
                                               blank_final, draw_placeholders=False)
    canvas = Image.open(blank_final).convert("RGB")

    seam_mask = content_mask.filter(ImageFilter.GaussianBlur(2))
    result = Image.composite(canvas, bg_result, seam_mask)

    model_tag = "klein9b" if "9B" in args.model_id else "klein4b"
    final = REPO_ROOT / f"card_{tag}_comparison_final_bgafter_{model_tag}_{args.design}.png"
    result.save(final)
    total_s = time.time() - t_start
    _log(f"DONE load={load_s:.1f}s parallel(icon+bg)={parallel_s:.1f}s "
         f"total={total_s:.1f}s -> {final}")


def filled_path_for(tag: str) -> Path:
    return COMPARISON_DIR / f"card_{tag}_comparison_boxes_filled.json"


if __name__ == "__main__":
    main()
