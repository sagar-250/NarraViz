"""One-shot A/B: regenerate a comparison card's icons with FLUX.2-klein-9B
using the SAME batched-sequential call pattern as generate_icons_04_schnell.py
(one pipe() call, prompt=[...] batch of N independent 448x448 icons, no
gating/regions) -- unlike run_card_icons.py, which uses the
gated-parallel single-grid-canvas approach. This isolates the model swap
(schnell -> klein9b) from the generation-strategy swap (batched -> gated).

Reuses generate_icons_04_schnell.prompt_for()/load_icon_jobs() so prompts are
identical to the schnell run -- the only difference is which pipeline
generates them.

Output (repo root):
  icons_klein9b_batched/card_{id}_<role>.png
  icons_klein9b_batched/card_{id}_timing.json

  python run_card_icons_batched.py --card-id 2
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

sys.path.insert(0, str(SCHNELL_DIR / "common"))
sys.path.insert(0, str(REPO_ROOT))

from generate_icons_04_schnell import load_icon_jobs, prompt_for  # noqa: E402
import standalone_gated_klein_icons as K  # noqa: E402

GEN_RES = 448   # %16==0, matches generate_icons_04_schnell.py's per-icon canvas
STEPS = 4
SEED = 42

# role -> hand-picked better description, overriding the auto-generated label
# for roles where the literal label rendered as an unrecognizable blob (see
# card_02's col_left_icon/col_right_icon: "crowded sidewalk"/"traffic control
# barrier" -> fridge-shaped blob / bench). Keyed by (card tag, role) since
# role names are reused across cards with different underlying meanings.
DESC_OVERRIDES: dict[tuple[str, str], str] = {
    ("02", "col_left_icon"): "group of pedestrians walking crowded together on a sidewalk",
    ("02", "col_right_icon"): "striped traffic barricade sawhorse",
    ("02", "banner_icon"): "data dashboard tracking visitor flow",
}


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--model-id", default=K.MODEL_ID_DEFAULT)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--gen-res", type=int, default=GEN_RES,
                     help="per-icon square canvas size in px (must keep %%16==0)")
    args = ap.parse_args()
    assert args.gen_res % 16 == 0, "--gen-res must be %16==0 for VAE/latent packing"

    tag = f"{args.card_id:02d}"
    filled_path = COMPARISON_DIR / f"card_{tag}_comparison_boxes_filled.json"
    out_dir = args.out_dir or (REPO_ROOT / "icons_klein9b_batched")
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = load_icon_jobs(filled_path)
    jobs = [(role, DESC_OVERRIDES.get((tag, role), desc)) for role, desc in jobs]
    _log(f"card {tag}: {len(jobs)} icon jobs, batched single pipe() call, "
         f"model={args.model_id}, steps={args.steps}, gen_res={args.gen_res}")

    _log(f"loading {args.model_id} ...")
    t0 = time.time()
    pipe = K.load_klein(args.model_id)
    load_s = time.time() - t0
    _log(f"loaded in {load_s:.1f}s")

    prompts = [prompt_for(role, desc) for role, desc in jobs]
    generators = [torch.Generator("cuda").manual_seed(args.seed + i) for i in range(1, len(jobs) + 1)]

    t0 = time.time()
    images = pipe(
        prompt=prompts,
        height=args.gen_res,
        width=args.gen_res,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=generators,
    ).images
    gen_s = time.time() - t0

    for i, ((role, desc), img) in enumerate(zip(jobs, images), 1):
        out = out_dir / f"card_{tag}_{role}.png"
        img.save(out)
        print(f"  [{i}/{len(jobs)}] {role} ({desc!r}) -> {out}")

    (out_dir / f"card_{tag}_timing.json").write_text(json.dumps(
        {"model_id": args.model_id, "mode": "batched", "steps": args.steps,
         "n_icons": len(jobs), "load_s": round(load_s, 2), "gen_s": round(gen_s, 2)},
        indent=2))
    _log(f"done: {len(jobs)} icons in {gen_s:.1f}s ({gen_s / len(jobs):.2f}s/icon) -> {out_dir}")


if __name__ == "__main__":
    main()
