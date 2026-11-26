"""Full timeline+stats+chart+banner pipeline, mirroring comparison/generate_
card_klein9b_full.py's Stage1/Stage2/Stage3 architecture exactly:

Stage 1 (concurrent, different resource classes so they don't clash):
  (A) fill_timeline_content() -- a real network call to the LLM proxy.
  (B) load Klein9B once, build a freeze mask from the UNION of the n=4..7
      milestone-count layouts (fill_timeline_content.N_RANGE, stats count is
      fixed) -- valid regardless of which step count the LLM eventually
      returns, so this needs ZERO information from (A) -- and run
      background diffusion against a blank white x0.

Stage 2 (concurrent, on the SAME already-loaded pipe -- no second load):
  (C) batch icon-gen from the real boxes (A) just returned.
  (D) render_text_timeline.render_text_timeline() onto the background (B)
      just produced, AND render_charts() (matplotlib bar chart from (A)'s
      graph_data) -- both CPU-only, zero dependency on icon pixel content.
      Run in a forked process pool, not threads, matching comparison's
      finding that a GIL-holding icon-gen loop starves threaded CPU work
      for no real overlap.

Stage 3: composite_timeline() on top of the text+bg canvas -- draws the
connector line/markers/dividers/banner band, pastes the chart image, and
pastes icons. No final hard-seam step needed -- content is pasted fresh
after diffusion.

Chart color: derived from the Stage-1 background's own "__<color>" filename
suffix via accent_color.py (same mechanism run_timeline_pipeline.py's
stage_chart already uses), so it matches --color without hardcoding a
fixed accent per template.

  python generate_card_full.py --card-id 0 --design confetti_sparkle --color navy
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image, ImageChops

TIMELINE_DIR = Path(__file__).parent
SCHNELL_DIR = TIMELINE_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(TIMELINE_DIR))
sys.path.insert(0, str(SCHNELL_DIR / "common"))
sys.path.insert(0, str(REPO_ROOT))
import composite_timeline  # noqa: E402
import content_mask  # noqa: E402
import fill_timeline_content  # noqa: E402
import render_text_timeline  # noqa: E402
import standalone_gated_klein_icons as K  # noqa: E402
import timeline_geometry as tg  # noqa: E402
from accent_color import ACCENT_COLORS  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from klein_bg import COLOR_WORDS, STYLES, build_prompt  # noqa: E402
from generate_chart import generate_chart  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs, prompt_for  # noqa: E402
from generate_icons_04_schnell import get_pipeline as get_schnell_pipeline  # noqa: E402
from generate_icons_04_schnell import preload_async as preload_schnell_async  # noqa: E402
from generate_decor import generate_card_decor  # noqa: E402
from llm_client import LLMClient  # noqa: E402

W, H = tg.DEFAULT_W, tg.DEFAULT_H
ICON_GEN_RES = 448
FILL_MODEL_DEFAULT = "gpt-4.1-nano"
SEED = 42
WHITE = Image.new("RGB", (W, H), (255, 255, 255))


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _timeline_icon_diam(role: str, box_w_px: float, box_h_px: float) -> float:
    """Mirrors composite_timeline.composite_timeline()'s place_icon() calls:
    stat_icon_* badges scale up from the box's own min dimension by _BADGE_SCALE,
    while timeline_icon_* paste at exactly the box's min dimension (their box is
    already sized to the ribbon's circle). The banner has no generated icon any
    more -- it is bookended by two translucent decor washes instead."""
    if role.startswith("timeline_icon_"):
        return min(box_w_px, box_h_px)
    return min(box_w_px, box_h_px) * composite_timeline._BADGE_SCALE


def render_charts(graph_data: dict, chart_path: Path, color: tuple) -> None:
    """CPU-only (matplotlib) -- no dependency on icon pixels or GPU, so this
    can run in the same process pool as text-render, concurrently with
    icon-gen on the GPU."""
    generate_chart(graph_data["title"], graph_data["categories"], graph_data["values"],
                    chart_path, color=color)


def build_superset_mask(card_tag: str, white_path: Path) -> Image.Image:
    """Union of the n=4..7 milestone-count layouts' content masks -- built
    from layout geometry alone, before the LLM has returned anything."""
    empty_icon_dir = Path("/tmp") / f"_timeline_full_pipe_empty_icons_{card_tag}"
    empty_icon_dir.mkdir(exist_ok=True)
    masks = []
    n_min, n_max = fill_timeline_content.N_RANGE
    for n in range(n_min, n_max + 1):
        boxes = tg.generate_timeline_layout(n)
        placeholder = Path("/tmp") / f"_timeline_full_pipe_placeholder_{card_tag}_n{n}.png"
        composite_timeline.composite_timeline(
            boxes, white_path, None, empty_icon_dir, card_tag, placeholder,
            draw_placeholders=False)
        canvas = Image.open(placeholder).convert("RGB")
        masks.append(content_mask.build_content_mask(
            canvas, boxes, icon_diam_fn=_timeline_icon_diam, dilate_px=6, bbox_pad_px=8))
    union = masks[0]
    for m in masks[1:]:
        union = ImageChops.lighter(union, m)
    return union


def stage1_fill(card_id: int, plan_path: Path, fill_model: str, card: dict | None = None) -> tuple[list[dict], dict, float]:
    t0 = time.time()
    if card is None:
        card = fill_timeline_content.load_card_facts(card_id, plan_path)
    client = LLMClient(model=fill_model)
    boxes, graph_data = fill_timeline_content.fill_timeline_content(
        card["facts"], card["key_stat"], card["topic"], client=client)
    dt = time.time() - t0
    _log(f"[fill] LLM content-fill done in {dt:.1f}s ({sum(1 for b in boxes if b['role'].startswith('timeline_icon_'))} steps)")
    return boxes, graph_data, dt


def stage1_bg(pipe, design: str, color: str, seed: int, bg_steps: int,
              card_tag: str, white_path: Path, feather_px: int, dilate_px: int,
              bbox_pad_px: int):
    """Assumes `pipe` is already loaded (production: model stays warm in
    memory, load time is not part of a per-request latency budget)."""
    mask = build_superset_mask(card_tag, white_path)
    n_rows, n_cols = K.grid_shape(W, H)
    preserve_w = content_mask.token_preserve_weight(mask, n_rows, n_cols, feather_px=feather_px)
    prompt = build_prompt(design, color)
    x0 = K.encode_to_packed_latent(pipe, WHITE, W, H)
    gen = torch.Generator("cuda").manual_seed(seed)
    cb = K.make_freeze_callback(x0, preserve_w.to(pipe._execution_device), gen, bg_steps)

    t1 = time.time()
    out = pipe(prompt=prompt, width=W, height=H, num_inference_steps=bg_steps,
               guidance_scale=0.0, generator=gen, callback_on_step_end=cb,
               callback_on_step_end_tensor_inputs=["latents"])
    bg_s = time.time() - t1
    _log(f"[bg] background diffused in {bg_s:.1f}s (superset mask, blank x0)")
    return out.images[0], bg_s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--bg", choices=["blank", "diffuse"], default="blank",
                     help="blank (default): plain white canvas, no Klein9B at all -- "
                          "the ribbon/icons/decor supply the visual interest, and this "
                          "skips both the ~14s model load and the ~12s diffusion. "
                          "diffuse: generate a background with FLUX.2-klein (needs "
                          "--design).")
    ap.add_argument("--design", choices=list(STYLES), default=None,
                     help="[--bg diffuse only] background style")
    ap.add_argument("--color", choices=list(COLOR_WORDS), default="navy")
    ap.add_argument("--model-id", default=K.MODEL_ID_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--icon-steps", type=int, default=4)
    ap.add_argument("--bg-steps", type=int, default=4)
    ap.add_argument("--gen-res", type=int, default=ICON_GEN_RES)
    ap.add_argument("--dilate-px", type=int, default=6)
    ap.add_argument("--bbox-pad-px", type=int, default=8)
    ap.add_argument("--feather-px", type=int, default=10)
    ap.add_argument("--plan", type=Path, default=REPO_ROOT / "infograph_plan_v3.json")
    ap.add_argument("--out-icon-dir", type=Path, default=None)
    ap.add_argument("--fill-model", default=FILL_MODEL_DEFAULT)
    ap.add_argument("--facts-json", type=Path, default=None,
                     help="load the card straight from an infographic_pipeline facts.json "
                          "(matched by infographics[].index == --facts-index) instead of "
                          "--plan; --card-id still only picks the output tag")
    ap.add_argument("--facts-index", type=int, default=None,
                     help="1-based infographics[].index to pull from --facts-json")
    args = ap.parse_args(argv)
    assert args.gen_res % 16 == 0
    assert args.color in ACCENT_COLORS, f"--color {args.color!r} has no accent_color.py entry"
    if args.bg == "diffuse" and args.design is None:
        ap.error("--bg diffuse needs --design")
    bg_tag = args.design if args.bg == "diffuse" else "blank"

    card = (load_card_from_facts_json(args.facts_index, args.facts_json)
            if args.facts_json else None)

    icon_dir = args.out_icon_dir or (REPO_ROOT / "icons_klein9b_batched")
    icon_dir.mkdir(parents=True, exist_ok=True)

    white_bg_path = REPO_ROOT / "backgrounds" / "_blank_white.png"
    white_bg_path.parent.mkdir(parents=True, exist_ok=True)
    WHITE.save(white_bg_path)

    # Klein9B is ONLY needed to diffuse a background. With --bg blank we never
    # touch it -- no load, no diffusion -- which is most of this script's wall time.
    pipe, load_s = None, 0.0
    if args.bg == "diffuse":
        _log(f"getting {args.model_id} (warm already if preload_async() ran during clustering/extraction) ...")
        t_load = time.time()
        pipe = K.get_pipeline(args.model_id)
        load_s = time.time() - t_load
        _log(f"[preload] pipe ready in {load_s:.1f}s (excluded from latency report)")

    # ---- icons render on FLUX.1-schnell, not Klein9B -- kick its load off now
    # so it overlaps Stage 1 (LLM fill + background diffusion) instead of adding
    # a second serial model-load cost before Stage 2.
    # This MUST come after Klein9B is resident, not before: two large diffusers
    # pipelines calling .to("cuda") concurrently trips
    # `NotImplementedError: Cannot copy out of meta tensor` in whichever one
    # loses the race, because accelerate's meta-device init is not thread-safe.
    # Stage 1 is long enough (LLM call + 4-step diffusion) to still hide most of
    # the ~15-20s schnell load. ----
    preload_schnell_async()

    t_start = time.time()
    tag = f"{args.card_id:02d}"

    # ---- Stage 1: LLM-fill, || Klein9B bg-gen when one is being diffused ----
    t0 = time.time()
    if args.bg == "diffuse":
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_fill = pool.submit(stage1_fill, args.card_id, args.plan, args.fill_model, card)
            f_bg = pool.submit(stage1_bg, pipe, args.design, args.color, args.seed,
                                args.bg_steps, tag, white_bg_path, args.feather_px,
                                args.dilate_px, args.bbox_pad_px)
            boxes, graph_data, fill_s = f_fill.result()
            bg_image, bg_s = f_bg.result()
    else:
        boxes, graph_data, fill_s = stage1_fill(args.card_id, args.plan, args.fill_model, card)
        bg_image, bg_s = WHITE.copy(), 0.0
    stage1_wall = time.time() - t0
    _log(f"[stage1] fill={fill_s:.1f}s bg_diffuse={bg_s:.1f}s "
         f"wall={stage1_wall:.1f}s (serial sum would be {fill_s + bg_s:.1f}s)")

    bg_path = REPO_ROOT / f"card_{tag}_timeline_bg_klein9b_{bg_tag}__{args.color}.png"
    bg_image.save(bg_path)
    color = composite_timeline._ICON_COLOR

    # bake the opaque banner band into the background BEFORE text is drawn on
    # top of it in Stage 2, so banner_heading/banner_text render fully opaque
    composite_timeline.bake_banner_band(boxes, bg_path, bg_path)

    filled_path = TIMELINE_DIR / f"card_{tag}_timeline_boxes_filled.json"
    filled_path.write_text(json.dumps(boxes, indent=2))
    graph_data_path = TIMELINE_DIR / f"card_{tag}_graph_data.json"
    graph_data_path.write_text(json.dumps(graph_data, indent=2))

    chart_path = TIMELINE_DIR / f"card_{tag}_chart.png"

    # ---- Stage 2: icon-gen (GPU, FLUX.1-schnell pipe, separate from Klein9B's
    # `pipe` above) || text-render onto the bg generated in stage 1 || chart
    # rendering -- all three are independent (text needs bg+boxes, chart needs
    # graph_data, icons need the GPU) so they overlap for free ----
    icon_pipe = get_schnell_pipeline()
    jobs = load_icon_jobs(filled_path)
    prompts = [prompt_for(role, desc) for role, desc in jobs]
    icon_generators = [torch.Generator("cuda").manual_seed(args.seed + i) for i in range(1, len(jobs) + 1)]

    text_canvas_path = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_timeline_text_only.png"
    text_canvas_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        text_future = pool.submit(render_text_timeline.render_text_timeline,
                                   bg_path, filled_path, text_canvas_path, args.color)
        chart_future = pool.submit(render_charts, graph_data, chart_path, color)

        icon_images = icon_pipe(
            prompt=prompts, height=args.gen_res, width=args.gen_res,
            num_inference_steps=args.icon_steps, guidance_scale=0.0,
            generator=icon_generators,
        ).images
        icon_gen_s = time.time() - t0

        # Top-right decor illustration: a SECOND, sequential call on the same
        # schnell pipe. It cannot join the batch above -- that call is fixed at
        # a square gen_res, and this one is wide (704x384) -- and it cannot run
        # in parallel either, since two concurrent pipe(...) calls on one
        # diffusers pipeline are unsafe. Still overlaps the text/chart futures.
        t_decor = time.time()
        generate_card_decor(boxes, icon_dir, tag, seed=args.seed, steps=args.icon_steps)
        decor_s = time.time() - t_decor

        text_future.result()
        chart_future.result()
    stage2_wall = time.time() - t0
    _log(f"[stage2] icon_gen={icon_gen_s:.1f}s decor_gen={decor_s:.1f}s "
         f"wall={stage2_wall:.1f}s (text-render + chart-render overlapped underneath)")

    for (role, desc), img in zip(jobs, icon_images):
        img.save(icon_dir / f"card_{tag}_{role}.png")
    _log(f"[icons] saved {len(jobs)} icons -> {icon_dir}")

    # ---- Stage 3: composite_timeline stamps the ribbon asset, pastes the
    # milestone/stat/banner icons, the chart image and the translucent decor, on
    # top of the text+bg canvas. done -- no seam/recompose step needed.
    # NOTE the ordering: text was rendered in Stage 2, so everything pasted here
    # lands ON TOP of it. That is fine only because the geometry keeps the ribbon
    # band and the decor box clear of every text box (asserted in
    # timeline_geometry.py's self-test). ----
    model_tag = "klein9b" if "9B" in args.model_id else "klein4b"
    final = REPO_ROOT / f"card_{tag}_timeline_final_full_{model_tag}_{bg_tag}.png"
    composite_timeline.composite_timeline(boxes, text_canvas_path, chart_path, icon_dir, tag,
                                           final, draw_placeholders=False)

    total_s = time.time() - t_start
    _log("DONE")
    _log(f"  [excluded] model preload={load_s:.1f}s (production: model already warm, not counted below)")
    _log(f"  fill={fill_s:.1f}s  bg_diffuse={bg_s:.1f}s")
    _log(f"  stage1 wall={stage1_wall:.1f}s  (serial would be {fill_s + bg_s:.1f}s)")
    _log(f"  icon_gen={icon_gen_s:.1f}s  stage2 wall={stage2_wall:.1f}s (text-render + chart-render overlapped)")
    _log(f"  total (latency report, excl. model load)={total_s:.1f}s -> {final}")

    # the finished card is `final`; drop the intermediate per-card bg canvas so
    # it doesn't accumulate as scratch at the repo root.
    bg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
