"""Full tree (branching-milestone-timeline) card, FLUX.1-schnell EVERYWHERE,
on a plain WHITE canvas by default -- no Klein9B, no background diffusion.
The single-process schnell driver matching the other templates' generate_card
_klein9b_full.py, but simpler than timeline's: this archetype has no chart, no
translucent corner decor, and no order-swap (composite_tree draws the banner
band + icons, then render_text_tree draws text ON TOP -- the same composite->
render order as seq/dashboard), so there is no text/icon overlap to exploit
and no superset-mask bookkeeping.

  Stage 1: LLM content-fill (fill_tree_content) -- a network call. Overlaps
           the FLUX.1-schnell model load kicked off just before it.
  Stage 2: one batched schnell icon-gen call for every step/child/banner icon.
  Stage 3: composite_tree (spine + elbow connectors + ring badges + icons +
           colored banner band + numbered corner badge) then render_text_tree
           (title, per-branch milestone/child text, gold banner heading + white
           banner body) on top.

The banner band's color and the numbered badge come from the white canvas's
"__<color>" filename suffix (accent_color.py), the same filename-based accent
plumbing every template uses -- so --color navy|emerald|burgundy|charcoal
tints the closing band without any pixel sampling. --design is accepted (so
run_lightweight_pipeline.py can pass the LLM-picked one through) but only
consulted under --bg diffuse; the default blank path ignores it.

  python generate_card_full.py --card-id 0 --color navy \\
      --facts-json ../../infographic_pipeline/runs/.../X_facts.json --facts-index 1
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from PIL import Image

TREE_DIR = Path(__file__).parent
SCHNELL_DIR = TREE_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(TREE_DIR))
sys.path.insert(0, str(SCHNELL_DIR / "common"))
sys.path.insert(0, str(REPO_ROOT))
import composite_tree  # noqa: E402
import fill_tree_content  # noqa: E402
import render_text_tree  # noqa: E402
import tree_geometry as tg  # noqa: E402
from accent_color import ACCENT_COLORS  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs, prompt_for  # noqa: E402
from generate_icons_04_schnell import get_pipeline as get_schnell_pipeline  # noqa: E402
from generate_icons_04_schnell import preload_async as preload_schnell_async  # noqa: E402
from llm_client import LLMClient  # noqa: E402

W, H = tg.DEFAULT_W, tg.DEFAULT_H
ICON_GEN_RES = 448
FILL_MODEL_DEFAULT = "gpt-4.1-nano"
SEED = 42
WHITE = Image.new("RGB", (W, H), (255, 255, 255))


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def stage1_fill(card_id: int, plan_path: Path, fill_model: str,
                card: dict | None = None) -> tuple[list[dict], float]:
    t0 = time.time()
    if card is None:
        card = fill_tree_content.load_card_facts(card_id, plan_path)
    client = LLMClient(model=fill_model)
    boxes = fill_tree_content.fill_tree_content(
        card["facts"], card["key_stat"], card["topic"], client=client)
    dt = time.time() - t0
    n = sum(1 for b in boxes if b["role"].startswith("step_icon_"))
    nc = sum(1 for b in boxes if b["role"].startswith("child_icon_"))
    _log(f"[fill] LLM content-fill done in {dt:.1f}s ({n} steps, {nc} children)")
    return boxes, dt


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--color", choices=list(ACCENT_COLORS), default="navy",
                     help="accent color for the closing banner band + numbered "
                          "badge, via the white bg's __<color> filename suffix "
                          "that composite_tree reads")
    ap.add_argument("--design", default=None,
                     help="accepted for run_lightweight_pipeline compatibility; only "
                          "consulted under --bg diffuse (this template's default blank "
                          "path ignores it)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--icon-steps", type=int, default=4)
    ap.add_argument("--gen-res", type=int, default=ICON_GEN_RES)
    ap.add_argument("--fill-model", default=FILL_MODEL_DEFAULT)
    ap.add_argument("--plan", type=Path, default=REPO_ROOT / "infograph_plan_v3.json")
    ap.add_argument("--out-icon-dir", type=Path, default=None)
    ap.add_argument("--facts-json", type=Path, default=None,
                     help="load the card straight from an infographic_pipeline facts.json "
                          "(matched by infographics[].index == --facts-index) instead of "
                          "--plan; --card-id still only picks the output tag")
    ap.add_argument("--facts-index", type=int, default=None,
                     help="1-based infographics[].index to pull from --facts-json")
    args = ap.parse_args(argv)
    assert args.gen_res % 16 == 0
    assert args.color in ACCENT_COLORS, f"--color {args.color!r} has no accent_color.py entry"

    card = (load_card_from_facts_json(args.facts_index, args.facts_json)
            if args.facts_json else None)

    icon_dir = args.out_icon_dir or (REPO_ROOT / "icons_klein9b_batched")
    icon_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.card_id:02d}"

    # plain white canvas; named with "__<color>" so composite_tree's accent
    # lookup (filename-suffix based) tints the closing band + numbered badge.
    bg_path = REPO_ROOT / f"card_{tag}_tree_bg_white__{args.color}.png"
    WHITE.save(bg_path)

    # icons render on schnell -- kick its load off now so it overlaps the LLM
    # content-fill below instead of a serial model-load before Stage 2.
    preload_schnell_async()

    t_start = time.time()

    # ---- Stage 1: LLM content-fill (white canvas, no diffusion) ----
    boxes, fill_s = stage1_fill(args.card_id, args.plan, args.fill_model, card)
    filled_path = TREE_DIR / f"card_{tag}_tree_boxes_filled.json"
    filled_path.write_text(json.dumps(boxes, indent=2))

        # bake the closing banner band onto the bg BEFORE text-render, so text can
    # render concurrently with icon-gen (on the baked bg) and the spine/badges/
    # icons composite on top afterwards (order-swap, like hub/timeline).
    composite_tree.bake_banner_band(boxes, bg_path, bg_path)

    # ---- Stage 2: one batched schnell icon call || text-render onto the baked
    # bg. The composite's spine/connectors/badges/icons are all disjoint from
    # text and the band is already baked, so text renders concurrently and is
    # composited over. ----
    icon_pipe = get_schnell_pipeline()
    jobs = load_icon_jobs(filled_path)
    prompts = [prompt_for(role, desc) for role, desc in jobs]
    gens = [torch.Generator("cuda").manual_seed(args.seed + i) for i in range(1, len(jobs) + 1)]

    text_canvas = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_tree_text_only__{args.color}.png"
    text_canvas.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=1) as pool:
        text_future = pool.submit(render_text_tree.render_text_tree,
                                  bg_path, filled_path, text_canvas, args.color)

        icon_images = icon_pipe(prompt=prompts, height=args.gen_res, width=args.gen_res,
                                num_inference_steps=args.icon_steps, guidance_scale=0.0,
                                generator=gens).images
        icon_gen_s = time.time() - t0
        for (role, _desc), img in zip(jobs, icon_images):
            img.save(icon_dir / f"card_{tag}_{role}.png")
        _log(f"[icons] {len(jobs)} icons in {icon_gen_s:.1f}s -> {icon_dir}")

        text_future.result()

    # ---- Stage 3: composite (spine + connectors + ring badges + icons +
    # numbered badge) ON TOP of the rendered text canvas; draw_banner=False
    # because the band was already baked onto the bg (so it can't cover text). ----
    final = REPO_ROOT / f"card_{tag}_tree_final_full_schnell.png"
    composite_tree.composite_tree(boxes, text_canvas, icon_dir, tag, final,
                                  draw_placeholders=False, draw_banner=False)

    # the finished card is `final`; drop the intermediate per-card bg canvas so
    # it doesn't accumulate as scratch at the repo root.
    bg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
