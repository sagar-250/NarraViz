"""Full boustrophedon numbered-cycle ("seq") card, FLUX.1-schnell EVERYWHERE,
on a plain WHITE canvas -- no Klein9B, no background diffusion. The single-
process schnell driver, matching the other templates' generate_card_klein9b_
full.py, with three seq-specific differences:

  * Content comes from an infographic_pipeline facts.json card
    (--facts-json/--facts-index), same as hub/timeline/etc.; with no
    --facts-json it falls back to the standalone literary demo in
    _demo_seq_facts.py (narrative beats fed in as the facts list).
  * It has type=='icon' node icons AND type=='photo' header/footer panels.
    BOTH are generated on schnell -- the "photo" boxes are just scene
    illustrations (cover-cropped into their panels by composite_seq), generated
    via generate_decor at each panel's own aspect ratio.
  * composite_seq draws arrows + icons + photos and render_text_seq draws text
    ON TOP of that composite (same order as dashboard), so -- unlike hero/
    timeline -- there is no text/icon overlap to exploit; text is the last step.

Arrow accent color comes from the white bg's "__<color>" filename suffix, the
same filename-based accent plumbing every other template uses.

  python generate_card_full.py --card-id 0 --color navy
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path

import torch
from PIL import Image

SEQ_DIR = Path(__file__).parent
SCHNELL_DIR = SEQ_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SEQ_DIR))
sys.path.insert(0, str(SCHNELL_DIR / "common"))
sys.path.insert(0, str(REPO_ROOT))
import composite_seq  # noqa: E402
import fill_seq_content  # noqa: E402
import render_text_seq  # noqa: E402
import seq_geometry as sg  # noqa: E402
import _demo_seq_facts as facts  # noqa: E402
from accent_color import ACCENT_COLORS  # noqa: E402
from generate_decor import generate_decor  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs, load_photo_jobs, prompt_for  # noqa: E402
from generate_icons_04_schnell import get_pipeline as get_schnell_pipeline  # noqa: E402
from generate_icons_04_schnell import preload_async as preload_schnell_async  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from llm_client import LLMClient  # noqa: E402

W, H = sg.DEFAULT_W, sg.DEFAULT_H
ICON_GEN_RES = 448
FILL_MODEL_DEFAULT = "gpt-4.1-nano"
SEED = 42
WHITE = Image.new("RGB", (W, H), (255, 255, 255))

# scene-illustration style for the header/footer "photo" panels: schnell,
# full-bleed (composite_seq cover-crops it into the panel), no text/frame.
PHOTO_STYLE = (
    "soft editorial illustration scene, muted natural palette, gentle even "
    "lighting, clean simple composition that fills the frame, no text, no "
    "letters, no numbers, no watermark, no logo, no border, no frame"
)


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _photo_dims(box_2d: list[int], long_side: int = 512) -> tuple[int, int]:
    """A %16 (w, h) close to the panel's own aspect, so generate_decor makes an
    illustration composite_seq barely has to crop."""
    ymin, xmin, ymax, xmax = box_2d
    bw, bh = (xmax - xmin), (ymax - ymin)
    aspect = (bw / bh) if bh else 1.0
    w, h = (long_side, long_side / aspect) if aspect >= 1 else (long_side * aspect, long_side)
    r16 = lambda v: max(128, int(round(v / 16)) * 16)
    return r16(w), r16(h)


def stage1_fill(fill_model: str, card: dict | None = None):
    t0 = time.time()
    client = LLMClient(model=fill_model)
    if card is not None:
        boxes = fill_seq_content.fill_seq_content(
            card["facts"], card["key_stat"], card["topic"], client=client)
    else:
        # standalone literary demo: beats in as the facts list, KICKER as key_stat
        boxes = fill_seq_content.fill_seq_content(
            facts.BEATS, facts.KICKER, facts.TOPIC, client=client)
    dt = time.time() - t0
    n = sum(1 for b in boxes if b["role"].startswith("node_badge_"))
    _log(f"[fill] LLM content-fill done in {dt:.1f}s ({n} nodes)")
    return boxes, dt


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--color", choices=list(ACCENT_COLORS), default="navy",
                     help="accent color for the connector arrows, via the white "
                          "bg's __<color> filename suffix that composite_seq reads")
    ap.add_argument("--design", default=None,
                     help="accepted for run_lightweight_pipeline compatibility; this "
                          "template's white-canvas path ignores it")
    ap.add_argument("--facts-json", type=Path, default=None,
                     help="load the card straight from an infographic_pipeline facts.json "
                          "(matched by infographics[].index == --facts-index) instead of "
                          "the literary demo; --card-id still only picks the output tag")
    ap.add_argument("--facts-index", type=int, default=None,
                     help="1-based infographics[].index to pull from --facts-json")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--icon-steps", type=int, default=4)
    ap.add_argument("--gen-res", type=int, default=ICON_GEN_RES)
    ap.add_argument("--fill-model", default=FILL_MODEL_DEFAULT)
    ap.add_argument("--out-icon-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    assert args.gen_res % 16 == 0

    card = (load_card_from_facts_json(args.facts_index, args.facts_json)
            if args.facts_json else None)


    icon_dir = args.out_icon_dir or (REPO_ROOT / "icons_klein9b_batched")
    icon_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.card_id:02d}"

    # plain white canvas; named with "__<color>" so composite_seq's
    # accent_color lookup (filename-suffix based) tints the connector arrows.
    bg_path = REPO_ROOT / f"card_{tag}_seq_bg_white__{args.color}.png"
    WHITE.save(bg_path)

    # icons + photo panels both render on schnell -- kick its load off now so it
    # overlaps the LLM content-fill below instead of a serial model-load.
    preload_schnell_async()

    t_start = time.time()

    # ---- Stage 1: LLM content-fill (white canvas, no diffusion) ----
    boxes, fill_s = stage1_fill(args.fill_model, card)

    filled_path = SEQ_DIR / f"card_{tag}_seq_boxes_filled.json"
    filled_path.write_text(json.dumps(boxes, indent=2))

    # ---- Stage 2: schnell node icons (batch) + photo panels || text-render onto
    # the white bg. Order-swap: nothing the composite draws (arrows, icons,
    # photos, divider) lands in a text region, so text can render CONCURRENTLY
    # with icon/photo gen and be composited over afterwards. ----
    icon_pipe = get_schnell_pipeline()
    jobs = load_icon_jobs(filled_path)
    prompts = [prompt_for(role, desc) for role, desc in jobs]
    gens = [torch.Generator("cuda").manual_seed(args.seed + i) for i in range(1, len(jobs) + 1)]

    text_canvas = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_seq_text_only__{args.color}.png"
    text_canvas.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=1) as pool:
        text_future = pool.submit(render_text_seq.render_text_seq,
                                  bg_path, filled_path, text_canvas)

        icon_images = icon_pipe(prompt=prompts, height=args.gen_res, width=args.gen_res,
                                num_inference_steps=args.icon_steps, guidance_scale=0.0,
                                generator=gens).images
        icon_gen_s = time.time() - t0
        for (role, _desc), img in zip(jobs, icon_images):
            img.save(icon_dir / f"card_{tag}_{role}.png")
        _log(f"[icons] {len(jobs)} node icons in {icon_gen_s:.1f}s -> {icon_dir}")

        # photo panels: one sequential schnell call each (each a different aspect,
        # so they can't join the square icon batch), via generate_decor.
        photo_jobs = load_photo_jobs(filled_path)
        t_ph = time.time()
        for i, (role, desc, box_2d) in enumerate(photo_jobs):
            w, h = _photo_dims(box_2d)
            generate_decor(desc, icon_dir / f"card_{tag}_{role}.png",
                           seed=args.seed + 500 + i, steps=args.icon_steps,
                           width=w, height=h, style=PHOTO_STYLE)
        photo_s = time.time() - t_ph
        _log(f"[photos] {len(photo_jobs)} illustration panels in {photo_s:.1f}s")

        text_future.result()

    # ---- Stage 3: composite (arrows + icons + photos) ON TOP of the rendered
    # text canvas -- disjoint regions, so nothing covers the text. ----
    final = REPO_ROOT / f"card_{tag}_seq_final_full_schnell.png"
    composite_seq.composite_seq(boxes, text_canvas, icon_dir, tag, final, draw_placeholders=False)
    bg_path.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
