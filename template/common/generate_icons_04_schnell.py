"""Generate hub-template icons with FLUX.1-schnell (text2img, no inpainting)
on CUDA. Generalized to read icon jobs from ANY filled box_2d/label/type/role
JSON (the output of fill_hub_content.py) instead of a hardcoded label list --
this script never had a fixed set of icons, it just generates whatever
`type == "icon"` boxes are present, keyed by their stable `role` field so
re-running content-fill with different phrasing never breaks filenames.

Canvas is plain white, so icons are generated standalone on a white
background and pasted directly onto the chosen background -- no inpainting,
no color-blending tricks needed.

NOTE: requires CUDA (diffusers.FluxPipeline). This will NOT run on the local
Mac session -- it's meant to be copied to a GPU-cloud machine and run there;
copy the resulting icons/card_*.png files back afterward.

  python generate_icons_04_schnell.py --boxes card_04_boxes_filled.json --out-dir icons --card-id 04
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

MODEL = "black-forest-labs/FLUX.1-schnell"


def _resolve_model(repo_id: str) -> str:
    """This box's FLUX.1-schnell is a GATED HF repo -- from_pretrained(repo_id)
    401s even with a token, and offline/local_files_only both fail; the only
    thing that works here is pointing from_pretrained at a fully-downloaded local
    snapshot FOLDER. Prefer such a snapshot -- the repo-root/.hf_cache copy first
    (the known-good one; $HF_HOME on this box points at a localssd cache that
    lacks the model), then $HF_HOME -- and fall back to the bare repo id on boxes
    that can fetch from HF."""
    sub = f"models--{repo_id.replace('/', '--')}"
    roots = [Path(__file__).resolve().parents[2] / ".hf_cache"]
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]))
    for root in roots:
        snaps = root / "hub" / sub / "snapshots"
        if snaps.is_dir():
            complete = [d for d in snaps.iterdir()
                        if d.is_dir() and (d / "model_index.json").exists()]
            if complete:
                return str(max(complete, key=lambda d: d.stat().st_mtime))
    return repo_id


MODEL_PATH = _resolve_model(MODEL)
GEN_RES = 448
STEPS = 4
SEED = 42
# NOTE: do not lower max_sequence_length below the diffusers default (512)
# to "speed things up" -- tested and reverted. FLUX.1-schnell's T5 encoding
# is sensitive to the padding length itself, not just whether real tokens
# get truncated: at max_sequence_length=224 (well above every real prompt's
# token count here), several icons rendered with less/wrong internal detail
# than at 512 (e.g. banner_icon's leaf emblem disappeared entirely), verified
# via matched-seed isolation against 512. Batching (below) is the safe win.

STYLE = (
    "flat icon style, filled with bold high-contrast colors "
    "appropriate to the object -- each distinct part of the object rendered "
    "in its own vivid, clearly distinguishable color rather than a single "
    "flat color or muted/pastel/washed-out tones, avoiding neon, fluorescent, "
    "or artificial cartoony colors, a thin outline and a few "
    "simple internal line details for texture, semi-flat design not a pure "
    "silhouette and not full line art, plain solid white background, "
    "no gradient, no drop shadow, no text, no letters, no border, no frame, "
    "no badge, minimalist, clean, centered, one single object only"
)

RICH_CIRCULAR_STYLE = (
    "small icon centered with a wide empty margin on all four sides, at least 15 percent "
    "blank padding top bottom left and right, the circular glowing frame and everything "
    "inside it fully visible and shrunk well inside the canvas, never touching or crossing "
    "the image edge, polished vector app icon illustration, glossy finish, vibrant "
    "saturated colors, crisp clean linework, dramatic rim lighting, high production quality"
)

TIMELINE_LINE_STYLE = (
    "standalone object icon, clean professional semi-flat vector illustration, "
    "bold contour with approximately 6px minimum stroke width at 512x512, "
    "readable when resized to 130px, filled with bold high-contrast "
    "colors appropriate to the object -- each distinct part in its own vivid, "
    "clearly distinguishable color (not a single flat color, not muted or "
    "pastel or washed-out tones, and not neon, fluorescent, or artificial "
    "cartoony colors) combined "
    "with clear internal details, like a polished infographic icon set, "
    "empty outline and not a featureless silhouette, at least three visible "
    "structural details, consistent rounded geometry, simple high-contrast design, "
    "plain solid white background for transparent compositing, no delicate hairlines, "
    "no thin 1-3px strokes, absolutely no circle, disc, ring, badge, background "
    "shape, or enclosing container around the object, no rectangular container, no text except when the "
    "requested symbol inherently requires one, "
    "no letters, no numbers, centered, one complete finished icon on a plain white "
    "background"
)

# role -> hand-tuned prompt override, for when the auto-generated description
# needs a manual nudge. Empty by default; edit as needed.
GLYPH_OVERRIDES: dict[str, str] = {}


def load_icon_jobs(boxes_path: Path) -> list[tuple[str, str]]:
    """(role, description) for every type=='icon' box in a *filled* json
    (output of fill_hub_content.fill_hub_content / .py). Keyed by `role`
    (stable, from hub_geometry), not by label text. Skips comparison's
    vs_icon -- composite_comparison.py draws "VS" directly as text rather
    than pasting a generated icon, so there is nothing to generate for it."""
    boxes = json.loads(boxes_path.read_text())
    return [(b["role"], b["label"].split(":", 1)[1].strip())
            for b in boxes if b["type"] == "icon" and b["role"] != "vs_icon"]


def load_photo_jobs(boxes_path: Path) -> list[tuple[str, str, list[int]]]:
    """(role, description, box_2d) for every type=='photo' box in a *filled*
    json (the seq template's header/footer illustration panels). Carries the
    box_2d so a caller can generate each illustration at roughly its panel
    aspect before composite_seq cover-crops it in. `photo` boxes are just
    schnell-generated scene illustrations -- keyed by stable `role`, same as
    load_icon_jobs."""
    boxes = json.loads(boxes_path.read_text())
    return [(b["role"], b["label"].split(":", 1)[1].strip(), b["box_2d"])
            for b in boxes if b["type"] == "photo"]


def prompt_for(role: str, desc: str, style_mode: str = "auto") -> str:
    if style_mode == "rich":
        return f"{RICH_CIRCULAR_STYLE}, {GLYPH_OVERRIDES.get(role, desc)}"
    # TIMELINE_LINE_STYLE is the clean, frameless "infographic icon set" look
    # (explicitly NO circle/disc/ring/badge/container). Timeline's own icons
    # use it; the redesigned hub also uses it for every icon (spoke badges,
    # the big central icon, the banner bookends, and its stat row) so the hub
    # icons are plain objects that sit inside composite_hub's own drawn ring
    # rather than each carrying its own baked-in circular frame (double ring).
    use_line_style = (role.startswith("stat_icon_") or role.startswith("chart_fact_icon_")
                      or role.startswith("timeline_icon_")
                      or role.startswith("spoke_icon_")
                      or role.startswith("node_icon_")
                      or role.startswith("step_icon_")     # tree milestones
                      or role.startswith("child_icon_")    # tree branch children
                      or role in ("banner_icon", "hub_icon", "closing_icon"))
    if role == "banner_icon" and desc.strip().lower() in {"smartphone silhouette", "smartphone"}:
        desc = "rising steps with upward arrow"
    style = TIMELINE_LINE_STYLE if use_line_style else STYLE
    return f"{GLYPH_OVERRIDES.get(role, desc)}, {style}"


_pipe = None
_pipe_lock = threading.Lock()
_preload_thread = None
_preload_error = None


def _load_pipeline():
    import torch
    from diffusers import FluxPipeline

    print(f"loading {MODEL} (from {MODEL_PATH}) ...")
    t0 = time.time()
    pipe = FluxPipeline.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    print(f"pipeline ready ({time.time() - t0:.1f}s)")
    return pipe


def preload_async() -> None:
    """Kick off FLUX.1-schnell loading onto the GPU in a background thread.
    Call this as early as possible (e.g. right when clustering/extraction
    starts) so the ~20s model-load cost overlaps with that CPU/API-bound
    work instead of blocking icon generation afterward. Safe to call more
    than once -- only the first call actually starts a thread."""
    global _preload_thread
    with _pipe_lock:
        if _pipe is None and _preload_thread is None:
            _preload_thread = threading.Thread(target=_preload_worker, daemon=True)
            _preload_thread.start()


def _preload_worker() -> None:
    global _pipe, _preload_error
    try:
        pipe = _load_pipeline()
    except BaseException as e:      # noqa: BLE001 -- recorded and re-raised below
        with _pipe_lock:
            _preload_error = e
        print(f"background preload of {MODEL} failed ({e!r}); "
              f"get_pipeline() will retry synchronously")
        return
    with _pipe_lock:
        _pipe = pipe


def get_pipeline():
    """Return the loaded FLUX pipeline, blocking until ready. Starts loading
    now if preload_async() was never called.

    Never returns None. The background load can fail even when a plain load
    would succeed: loading this pipeline in a thread while another large
    diffusers pipeline (e.g. FLUX.2-klein-9B in generate_card_full.py)
    loads concurrently trips `Cannot copy out of meta tensor` inside
    pipe.to("cuda") -- accelerate's meta-device init does not tolerate two
    racing loads. This used to leave _pipe as None and hand callers a bare
    `'NoneType' object is not callable` several stages later, so instead retry
    once here, synchronously, where nothing can race with us."""
    global _pipe, _preload_error
    preload_async()
    if _preload_thread is not None:
        _preload_thread.join()
    if _pipe is None:
        pipe = _load_pipeline()     # let a genuine failure propagate
        with _pipe_lock:
            _pipe, _preload_error = pipe, None
    return _pipe


def generate_icons(jobs: list[tuple[str, str]], out_dir: Path, card_id: str,
                    style: str = "auto", seed: int = SEED) -> None:
    """Run FLUX.1-schnell on CUDA for every (role, desc) job and save
    card_{card_id}_{role}.png into out_dir. Uses the shared preloaded
    pipeline if preload_async() was called earlier; otherwise loads it now."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = get_pipeline()

    prompts = [prompt_for(role, desc, style) for role, desc in jobs]
    generators = [torch.Generator("cuda").manual_seed(seed + i) for i in range(1, len(jobs) + 1)]

    t0 = time.time()
    images = pipe(
        prompt=prompts,
        height=GEN_RES,
        width=GEN_RES,
        num_inference_steps=STEPS,
        guidance_scale=0.0,
        generator=generators,
    ).images
    total = time.time() - t0

    for i, ((role, desc), img) in enumerate(zip(jobs, images), 1):
        out = out_dir / f"card_{card_id}_{role}.png"
        img.save(out)
        print(f"  [{i}/{len(jobs)}] {role} ({desc!r}) -> {out}")

    print(f"done: {len(jobs)} icons in {total:.1f}s ({total/len(jobs):.2f}s/icon)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="04")
    ap.add_argument("--style", choices=["auto", "rich"], default="auto",
                    help="auto (default): legacy per-role flat/timeline silhouette styles. "
                    "rich: force RICH_CIRCULAR_STYLE on every job -- full-color "
                    "glossy circular app-icon badges.")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="base seed (default: module SEED constant). Use a different value "
                    "to re-roll a bad render without touching unrelated icons.")
    args = ap.parse_args()

    jobs = load_icon_jobs(args.boxes)
    generate_icons(jobs, args.out_dir, args.card_id, style=args.style, seed=args.seed)


if __name__ == "__main__":
    main()
