"""Full KPI-dashboard pipeline, mirroring comparison/generate_card_klein9b_
full.py's Stage1/Stage2/Stage3 architecture -- with one deliberate deviation
in Stage 3 (see below).

Stage 1 (concurrent, different resource classes so they don't clash):
  (A) fill_dashboard_content() -- a real network call to the LLM proxy.
  (B) load Klein9B once, build a freeze mask from the UNION of the n=5..7
      step-count layouts (fill_dashboard_content.N_RANGE) -- valid
      regardless of which step count the LLM eventually returns, so this
      needs ZERO information from (A) -- and run background diffusion
      against a blank white x0.

Stage 2 (concurrent, on FLUX.1-schnell -- a SEPARATE pipe from Klein9B, kicked
off loading right after Klein so its load hides under Stage 1):
  (C) batch icon-gen from the real boxes (A) just returned, then one wide
      banner-decor bookend image (generate_card_decor), both on schnell.
  (D) render_charts() -- CPU-only matplotlib, dispatches to whichever
      chart_2 type (donut/bar/growth) fill_dashboard_content._pick_chart_type
      already chose (deterministically, from card_id -- not the LLM), plus
      the line chart. Zero dependency on icon pixel content. Run in a
      forked process, not a thread, matching comparison's finding that a
      GIL-holding icon-gen loop starves threaded CPU work for no real
      overlap.
      NOTE: text-render is deliberately NOT overlapped here, unlike every
      other template's driver -- see Stage 3.

Stage 3 (SEQUENTIAL, original order -- no order-swap trick):
  composite_dashboard() draws its own opaque banner-panel and card-badge
  FILLS (composite_dashboard.py's docstring: a pale rounded-rect behind
  banner_heading/banner_text, and a solid rounded-rect behind
  the card-number text) directly onto the canvas it's given. Those fills
  are specifically designed to sit UNDER text rendered by a later step --
  if text were rendered first (the order-swap trick used by hub/timeline/
  comparison, safe there because their compositors never paint filled
  rects under text regions), composite_dashboard's panel/badge fills would
  paint directly over that already-rendered text and destroy it. So this
  driver keeps the pipeline's ORIGINAL order here: composite_dashboard()
  first (on the bg from stage 1), then render_text_dashboard() on top.

Chart color: the fixed composite_dashboard._ICON_COLOR purple (same accent
used for every icon/badge/heading in this template), not derived from the
Stage-1 background's own color -- background color and template accent are
independently chosen (accent_color.py's navy/emerald/burgundy/charcoal map
doesn't even have a "purple" entry), so deriving chart color from the
background made charts mismatch the rest of the card. A donut chart_2
always uses the fixed composite_dashboard.DONUT_COLORS palette instead
(shared with the compositor's own legend swatches, so slice colors and
legend dots can't drift apart).

  python generate_card_full.py --card-id 3 --design confetti_sparkle --color navy
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image, ImageChops

DASHBOARD_DIR = Path(__file__).parent
SCHNELL_DIR = DASHBOARD_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(DASHBOARD_DIR))
sys.path.insert(0, str(SCHNELL_DIR / "common"))
sys.path.insert(0, str(REPO_ROOT))
import composite_dashboard  # noqa: E402
import content_mask  # noqa: E402
import dashboard_geometry as dg  # noqa: E402
import fill_dashboard_content  # noqa: E402
import render_text_dashboard  # noqa: E402
import standalone_gated_klein_icons as K  # noqa: E402
from accent_color import ACCENT_COLORS  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from klein_bg import COLOR_WORDS, STYLES, build_prompt  # noqa: E402
from generate_chart import (  # noqa: E402
    generate_chart, generate_donut_chart, generate_growth_chart, generate_line_chart,
)
from generate_icons_04_schnell import load_icon_jobs, prompt_for  # noqa: E402
from generate_icons_04_schnell import get_pipeline as get_schnell_pipeline  # noqa: E402
from generate_icons_04_schnell import preload_async as preload_schnell_async  # noqa: E402
from generate_decor import generate_card_decor  # noqa: E402
from llm_client import LLMClient  # noqa: E402

W, H = dg.DEFAULT_W, dg.DEFAULT_H
ICON_GEN_RES = 448
FILL_MODEL_DEFAULT = "gpt-4.1-nano"
SEED = 42
WHITE = Image.new("RGB", (W, H), (255, 255, 255))


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _dashboard_icon_diam(role: str, box_w_px: float, box_h_px: float) -> float:
    """Mirrors composite_dashboard.place_plain_icon()'s sizing: every call
    site uses size_from="max" (dim = max(box_w, box_h) * scale), with a
    role-dependent scale -- generalized here by role-prefix/exact-name
    instead of hardcoding a single template's role list."""
    if role.startswith("step_icon_"):
        scale = composite_dashboard._STEP_ICON_SCALE
    elif role.startswith("stat_icon_"):
        scale = composite_dashboard._STAT_ICON_SCALE
    elif role.startswith("bottom_icon_"):
        scale = composite_dashboard._BOTTOM_ICON_SCALE
    else:
        scale = 1.0
    return max(box_w_px, box_h_px) * scale


def render_charts(chart_data: dict, chart_0_path: Path, chart_1_path: Path, color: tuple) -> None:
    """CPU-only (matplotlib) -- no dependency on icon pixels or GPU, so this
    can run in the same process pool as icon-gen. Mirrors run_dashboard_
    pipeline.py's stage_chart() dispatch exactly (chart_2's type was already
    picked deterministically by fill_dashboard_content._pick_chart_type,
    from card_id -- not the LLM)."""
    line = chart_data["line"]
    generate_line_chart("", line["categories"], line["values"], chart_0_path,
                         width_px=670, height_px=159, color=color,
                         value_labels=line.get("value_labels"), multicolor=True)

    chart_2 = chart_data["chart_2"]
    chart_type = chart_2["type"]
    # 461x143 matches dashboard_geometry.GRAPH_1_FRAC's own pixel size
    # (w=0.30, h=0.14 at the 1536x1024 canvas) -- widened from 220 so a bar
    # chart's few short category bars get real breathing room on the right
    # instead of matplotlib's own layout leaving it empty, and so tick
    # labels get enough wrap_width to not squish together (see
    # generate_chart()'s avail_px/wrap_width math). Passing the box's real
    # aspect ratio here (rather than composite_dashboard resizing a
    # narrower image up to fit) keeps the chart's own layout undistorted.
    if chart_type == "donut":
        labels = [sl["label"] for sl in chart_2["slices"]]
        values = [sl["value"] for sl in chart_2["slices"]]
        generate_donut_chart(labels, values, composite_dashboard.DONUT_COLORS, chart_1_path,
                              width_px=220, height_px=220)
    elif chart_type == "bar":
        generate_chart("", chart_2["categories"], chart_2["values"], chart_1_path,
                        width_px=220, height_px=220, color=color)
    elif chart_type == "growth":
        generate_growth_chart(chart_2["before_value"], chart_2["after_value"],
                               chart_2["before_label"], chart_2["after_label"],
                               chart_2["delta_label"], chart_1_path,
                               width_px=220, height_px=220, color=color)
    else:
        raise ValueError(f"unknown chart_2 type {chart_type!r}")


def build_superset_mask(card_tag: str, white_path: Path) -> Image.Image:
    """Union of the n=5..7 step-count layouts' content masks -- built from
    layout geometry alone, before the LLM has returned anything."""
    empty_icon_dir = Path("/tmp") / f"_dashboard_full_pipe_empty_icons_{card_tag}"
    empty_icon_dir.mkdir(exist_ok=True)
    masks = []
    n_min, n_max = fill_dashboard_content.N_RANGE
    for n in range(n_min, n_max + 1):
        boxes = dg.generate_dashboard_layout(n)
        placeholder = Path("/tmp") / f"_dashboard_full_pipe_placeholder_{card_tag}_n{n}.png"
        composite_dashboard.composite_dashboard(
            boxes, white_path, {}, empty_icon_dir, card_tag, placeholder,
            draw_placeholders=False)
        canvas = Image.open(placeholder).convert("RGB")
        masks.append(content_mask.build_content_mask(
            canvas, boxes, icon_diam_fn=_dashboard_icon_diam, dilate_px=6, bbox_pad_px=8))
    union = masks[0]
    for m in masks[1:]:
        union = ImageChops.lighter(union, m)
    return union


def stage1_fill(card_id: int, plan_path: Path, fill_model: str,
                 card: dict | None = None) -> tuple[list[dict], dict, float]:
    t0 = time.time()
    if card is None:
        card = fill_dashboard_content.load_card_facts(card_id, plan_path)
    client = LLMClient(model=fill_model)
    boxes, chart_data = fill_dashboard_content.fill_dashboard_content(
        card["facts"], card["key_stat"], card["topic"], card_id, client=client)
    dt = time.time() - t0
    _log(f"[fill] LLM content-fill done in {dt:.1f}s ({sum(1 for b in boxes if b['role'].startswith('step_icon_'))} steps)")
    return boxes, chart_data, dt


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
                          "the panels/icons/banner-decor supply the visual interest, and "
                          "this skips both the model load and the diffusion. diffuse: "
                          "generate a background with FLUX.2-klein (needs --design).")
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

    # Klein9B is ONLY needed to diffuse a background. With --bg blank (the
    # default) we never touch it -- no load, no diffusion.
    pipe, load_s = None, 0.0
    if args.bg == "diffuse":
        _log(f"getting {args.model_id} (warm already if preload_async() ran during clustering/extraction) ...")
        t_load = time.time()
        pipe = K.get_pipeline(args.model_id)
        load_s = time.time() - t_load
        _log(f"[preload] pipe ready in {load_s:.1f}s (excluded from latency report)")

    # icons + banner decor render on FLUX.1-schnell -- kick its load off now so it
    # overlaps Stage 1 (LLM fill, + Klein bg diffusion when --bg diffuse) instead
    # of adding a serial model-load before Stage 2. MUST come after any Klein load,
    # not before: two large diffusers pipelines calling .to("cuda") concurrently
    # trips accelerate's non-thread-safe meta-device init.
    preload_schnell_async()

    t_start = time.time()
    tag = f"{args.card_id:02d}"

    # ---- Stage 1: LLM-fill, || Klein9B bg-gen only when one is being diffused ----
    t0 = time.time()
    if args.bg == "diffuse":
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_fill = pool.submit(stage1_fill, args.card_id, args.plan, args.fill_model, card)
            f_bg = pool.submit(stage1_bg, pipe, args.design, args.color, args.seed,
                                args.bg_steps, tag, white_bg_path, args.feather_px,
                                args.dilate_px, args.bbox_pad_px)
            boxes, chart_data, fill_s = f_fill.result()
            bg_image, bg_s = f_bg.result()
    else:
        boxes, chart_data, fill_s = stage1_fill(args.card_id, args.plan, args.fill_model, card)
        bg_image, bg_s = WHITE.copy(), 0.0
    stage1_wall = time.time() - t0
    _log(f"[stage1] fill={fill_s:.1f}s bg_diffuse={bg_s:.1f}s "
         f"wall={stage1_wall:.1f}s (serial sum would be {fill_s + bg_s:.1f}s)")

    bg_path = REPO_ROOT / f"card_{tag}_dashboard_bg_klein9b_{bg_tag}__{args.color}.png"
    bg_image.save(bg_path)
    color = composite_dashboard._ICON_COLOR

    filled_path = DASHBOARD_DIR / f"card_{tag}_dashboard_boxes_filled.json"
    filled_path.write_text(json.dumps(boxes, indent=2))
    chart_data_path = DASHBOARD_DIR / f"card_{tag}_dashboard_chart_data.json"
    chart_data_path.write_text(json.dumps(chart_data, indent=2))

    chart_0_path = DASHBOARD_DIR / f"card_{tag}_graph_0.png"
    chart_1_path = DASHBOARD_DIR / f"card_{tag}_graph_1.png"
    chart_paths = {"graph_0": chart_0_path, "graph_1": chart_1_path}

    # ---- Stage 2: icon-gen + banner decor (GPU, FLUX.1-schnell pipe, separate
    # from Klein9B's `pipe` above) || chart rendering -- independent (charts need
    # chart_data, icons need the GPU) so they overlap for free. Text-render is
    # deliberately NOT overlapped here -- see module docstring: composite_dashboard's
    # banner/badge fills must land BEFORE text, so text-render waits for Stage 3. ----
    icon_pipe = get_schnell_pipeline()
    jobs = load_icon_jobs(filled_path)
    prompts = [prompt_for(role, desc) for role, desc in jobs]
    icon_generators = [torch.Generator("cuda").manual_seed(args.seed + i) for i in range(1, len(jobs) + 1)]

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        chart_future = pool.submit(render_charts, chart_data, chart_0_path, chart_1_path, color)
        overlay_path = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_dashboard_text_overlay.png"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        text_future = pool.submit(render_text_dashboard.render_safe_text_overlay,
                                  filled_path, W, H, overlay_path, args.color)

        icon_images = icon_pipe(
            prompt=prompts, height=args.gen_res, width=args.gen_res,
            num_inference_steps=args.icon_steps, guidance_scale=0.0,
            generator=icon_generators,
        ).images
        icon_gen_s = time.time() - t0

        # banner-decor bookend: a SECOND, sequential call on the SAME schnell
        # pipe. It cannot join the batch above -- that call is fixed at a square
        # gen_res, and this one is wide -- and two concurrent pipe(...) calls on
        # one diffusers pipeline are unsafe, so it runs after the batch, still
        # overlapping the chart future underneath. One image; the composite
        # mirrors the right-hand copy.
        t_decor = time.time()
        generate_card_decor(boxes, icon_dir, tag, seed=args.seed, steps=args.icon_steps)
        decor_s = time.time() - t_decor

        chart_future.result()
        text_future.result()
    stage2_wall = time.time() - t0
    _log(f"[stage2] icon_gen={icon_gen_s:.1f}s decor_gen={decor_s:.1f}s "
         f"wall={stage2_wall:.1f}s (chart-render overlapped underneath)")

    for (role, desc), img in zip(jobs, icon_images):
        img.save(icon_dir / f"card_{tag}_{role}.png")
    _log(f"[icons] saved {len(jobs)} icons -> {icon_dir}")

    # ---- Stage 3: composite_dashboard draws its opaque banner-panel/card-badge
    # fills, then render_text_dashboard_finish alpha-composites the Stage-2
    # safe-text overlay and draws ONLY the banner/badge text on top of those
    # fills (all other text was already rendered concurrently with icon-gen in
    # Stage 2's render_safe_text_overlay). ----
    t3 = time.time()
    composited_path = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_dashboard_composited.png"
    composited_path.parent.mkdir(parents=True, exist_ok=True)
    composite_dashboard.composite_dashboard(boxes, bg_path, chart_paths, icon_dir, tag,
                                             composited_path, draw_placeholders=False)
    composite_s = time.time() - t3

    model_tag = "klein9b" if "9B" in args.model_id else "klein4b"
    final = REPO_ROOT / f"card_{tag}_dashboard_final_full_{model_tag}_{bg_tag}.png"
    t4 = time.time()
    render_text_dashboard.render_text_dashboard_finish(
        composited_path, overlay_path, filled_path, final, args.color)
    text_render_s = time.time() - t4
    stage3_wall = time.time() - t3
    _log(f"[stage3] composite={composite_s:.1f}s text_render={text_render_s:.1f}s "
         f"wall={stage3_wall:.1f}s (sequential by design, see module docstring)")

    total_s = time.time() - t_start
    _log("DONE")
    _log(f"  [excluded] model preload={load_s:.1f}s (production: model already warm, not counted below)")
    _log(f"  fill={fill_s:.1f}s  bg_diffuse={bg_s:.1f}s")
    _log(f"  stage1 wall={stage1_wall:.1f}s  (serial would be {fill_s + bg_s:.1f}s)")
    _log(f"  icon_gen={icon_gen_s:.1f}s  stage2 wall={stage2_wall:.1f}s (chart-render overlapped)")
    _log(f"  composite={composite_s:.1f}s  text_render={text_render_s:.1f}s  stage3 wall={stage3_wall:.1f}s (sequential)")
    _log(f"  total (latency report, excl. model load)={total_s:.1f}s -> {final}")

    # the finished card is `final`; drop the intermediate per-card bg canvas so
    # it doesn't accumulate as scratch at the repo root.
    bg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
