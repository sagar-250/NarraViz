"""Generate a comparison-card background with FLUX.2-klein (4B or 9B) instead
of picking one of the premade backgrounds/gptimage_variants/colors/*.png
files. Plain single-region txt2img (no gating needed -- both styles keep the
center empty by construction), then re-runs composite+render on top of the
SAME fill/chart/icon artifacts already on disk for a card, so the only
difference from the existing final image is the background source.

  python generate_background_klein.py --card-id 2 --design confetti_sparkle \
      --color navy --model-id black-forest-labs/FLUX.2-klein-9B --icon-dir ../../icons_klein9b_cell256
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

COMPARISON_DIR = Path(__file__).parent
SCHNELL_DIR = COMPARISON_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCHNELL_DIR / "common"))
import composite_comparison  # noqa: E402
import render_text_comparison  # noqa: E402
import standalone_gated_klein_icons as K  # noqa: E402
# BASE/COLOR_WORDS/STYLES/build_prompt moved to the shared utils module
# template/common/klein_bg.py; re-exported here for backward compatibility with
# this file's CLI and the comparison-internal helpers that still import them.
from klein_bg import BASE, COLOR_WORDS, STYLES, build_prompt  # noqa: E402,F401

W, H = 1536, 1024   # matches backgrounds/gptimage_variants/colors/*.png size; both %16==0
SEED = 42


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--design", choices=list(STYLES), required=True)
    ap.add_argument("--color", choices=list(COLOR_WORDS), default="navy")
    ap.add_argument("--model-id", default=K.MODEL_ID_DEFAULT)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--icon-dir", type=Path, required=True,
                     help="dir with card_{id}_<role>.png icons to composite in")
    args = ap.parse_args()

    tag = f"{args.card_id:02d}"
    prompt = build_prompt(args.design, args.color)
    _log(f"prompt: {prompt}")

    _log(f"loading {args.model_id} ...")
    t0 = time.time()
    pipe = K.load_klein(args.model_id)
    load_s = time.time() - t0
    _log(f"loaded in {load_s:.1f}s")

    t0 = time.time()
    bg_img = pipe(prompt=prompt, width=W, height=H, num_inference_steps=args.steps,
                  guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(args.seed)).images[0]
    gen_s = time.time() - t0
    model_tag = "klein9b" if "9B" in args.model_id else "klein4b"
    bg_out = REPO_ROOT / "backgrounds" / f"{model_tag}_{args.design}__{args.color}.png"
    bg_out.parent.mkdir(parents=True, exist_ok=True)
    bg_img.save(bg_out)
    _log(f"generated background in {gen_s:.1f}s -> {bg_out}")

    filled_path = COMPARISON_DIR / f"card_{tag}_comparison_boxes_filled.json"
    boxes = json.loads(filled_path.read_text())
    chart_paths = {f"graph_{k}": COMPARISON_DIR / f"card_{tag}_graph_{k}.png" for k in range(3)}

    suffix = f"_{model_tag}_{args.design}"
    composited = REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_comparison_composited{suffix}.png"
    composited.parent.mkdir(parents=True, exist_ok=True)
    composite_comparison.composite_comparison(boxes, bg_out, chart_paths, args.icon_dir, tag, composited)
    _log(f"composited -> {composited}")

    final = REPO_ROOT / f"card_{tag}_comparison_final{suffix}.png"
    render_text_comparison.render_text_comparison(composited, filled_path, final)
    _log(f"DONE load={load_s:.1f}s gen={gen_s:.1f}s -> {final}")


if __name__ == "__main__":
    main()
