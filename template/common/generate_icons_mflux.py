"""Generate hub-template icons with FLUX.1-schnell via the local mflux CLI
(MLX, Apple Silicon) -- the local-Mac equivalent of generate_icons_04_schnell.py
(which requires CUDA/diffusers and is meant for a GPU-cloud handoff). Reads
icon jobs from any filled box_2d/label/type/role JSON via the same
load_icon_jobs() used by the CUDA script, so both generators are
interchangeable from run_hub_pipeline.py's point of view.

  python generate_icons_mflux.py --boxes card_04_boxes_filled.json --out-dir ../icons --card-id 04
"""
import argparse
import subprocess
import time
from pathlib import Path

from generate_icons_04_schnell import prompt_for, load_icon_jobs

STEPS = "4"
SEED = 777   # incremented per icon (SEED + i) for variety, matching
             # generate_icons_04_schnell.py's torch.Generator seeding
QUANTIZE = "8"
SIZE = "512"

def gen_one(prompt: str, out_path: Path, seed: int = SEED) -> float:
    # mflux resolves its output relative to the process directory.  Resolve
    # here so callers can safely pass paths such as ``../icons``.
    out_path = out_path.resolve()
    # Regeneration is an intentional pipeline operation; mflux otherwise
    # exits with an error when the target PNG already exists.
    if out_path.exists():
        out_path.unlink()
    metadata_path = out_path.with_name(f"{out_path.stem}.metadata.json")
    if metadata_path.exists():
        metadata_path.unlink()
    cmd = [
        "mflux-generate", "--model", "schnell", "--prompt", prompt,
        "--steps", STEPS, "--seed", str(seed), "--quantize", QUANTIZE,
        "--width", SIZE, "--height", SIZE, "--output", str(out_path),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    # mflux-generate appends a stray "_1" suffix to --output because --seed is
    # internally a list even with one value -- rename it back if present.
    suffixed = out_path.with_name(f"{out_path.stem}_1{out_path.suffix}")
    if suffixed.exists():
        suffixed.replace(out_path)
    suffixed_meta = out_path.with_name(f"{out_path.stem}_1.metadata.json")
    meta = out_path.with_name(f"{out_path.stem}.metadata.json")
    if suffixed_meta.exists():
        suffixed_meta.replace(meta)
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="04")
    args = ap.parse_args()

    jobs = load_icon_jobs(args.boxes)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    total = 0.0
    for i, (role, desc) in enumerate(jobs, 1):
        prompt = prompt_for(role, desc)
        out = args.out_dir / f"card_{args.card_id}_{role}.png"
        dt = gen_one(prompt, out, seed=SEED + i)
        total += dt
        print(f"  [{i}/{len(jobs)}] {role} ({desc!r}) -> {out}  ({dt:.1f}s)")

    print(f"done: {len(jobs)} icons in {total:.1f}s")


if __name__ == "__main__":
    main()
