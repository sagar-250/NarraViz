"""Orchestrate the full hub-and-spoke pipeline for one card.

Stages:
  geometry   - sanity-check hub_geometry.py (no output; see preview stage)
  preview    - render bbox-only previews for N=5,6,7,8 + hand-placed
               reference (CHECKPOINT: look at these before trusting `fill`)
  fill       - facts -> content (fill_hub_content.py), using card's facts
               from infograph_plan_v3.json -> card_{id}_boxes_filled.json
  background - record the fixed plain-white hub background in the manifest
               (no VLM pick -- the redesigned hub is a clean white layout)
  icon-jobs  - dump the icon job list (role -> description) for the GPU-cloud
               handoff; ALSO prints the exact command to run there
  composite  - background + arrows + badge/icon paste (composite_hub.py),
               using whatever icons already exist in --icon-dir (missing
               ones render as red placeholder markers, not an error)
  render     - draw the actual text into every box (render_text_hub.py)
  all        - {fill, background in parallel} -> {icon-jobs, draft
               composite+render in parallel} -> final composite+render
               (bakes in whatever icon-jobs produced; cheap re-run)
               (does NOT include the preview checkpoint -- run that
               separately first and confirm before using `all`/`fill`)

  python schnell/run_hub_pipeline.py --card-id 4 --stage all
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import composite_hub
import fill_hub_content
import preview_hub_bboxes
import render_text_hub

HUB_DIR = Path(__file__).parent
SCHNELL_DIR = HUB_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
from card_facts import load_card_from_facts_json  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs  # noqa: E402

# The redesigned hub is a clean white two-column layout; a patterned VLM-picked
# background fights the icons+text, so hub cards use a fixed plain-white bg.
HUB_BACKGROUND = REPO_ROOT / "backgrounds" / "_blank_white.png"


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": HUB_DIR / f"card_{tag}_boxes_filled.json",
        "manifest": HUB_DIR / f"card_{tag}_pipeline_manifest.json",
        "icon_jobs": HUB_DIR / f"card_{tag}_icon_jobs.json",
        "icon_dir": REPO_ROOT / "icons",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_hub_composited.png",
        "final": REPO_ROOT / f"card_{tag}_hub_final.png",
    }


def stage_preview() -> None:
    preview_hub_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/hub_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int, card: dict | None = None) -> dict:
    p = _paths(card_id)
    if card is None:
        card = fill_hub_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    boxes = fill_hub_content.fill_hub_content(card["facts"], card["key_stat"], card["topic"])
    p["filled"].write_text(json.dumps(boxes, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("spoke_icon_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n} spokes)")
    return {"topic": card["topic"], "n_spokes": n}


def stage_background(card_id: int, manifest: dict, card: dict | None = None) -> Path:
    """Hub cards use a fixed PLAIN WHITE background -- no VLM pick (see
    HUB_BACKGROUND). `card` is accepted for signature compatibility with the
    other stages but unused here."""
    p = _paths(card_id)
    manifest["background"] = str(HUB_BACKGROUND)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return HUB_BACKGROUND


# Scene style for the two corner illustrations. Generated in NORMAL bold flat
# colors that FILL the frame (not "pale" -- a washed-out generation ends up
# invisible once composited); the translucency comes entirely from
# composite_hub's DECOR_OPACITY + organic vignette, like the comparison template.
DECOR_STYLE = ("flat vector illustration scene that fills the frame, clean bold colors, "
               "simple shapes, plain solid white background, no text, no border, no frame")


def _decor_jobs(filled_path: Path) -> list[tuple[str, str]]:
    """(role, description) for the two type=='decor' corner illustrations
    (skipped by load_icon_jobs, which only returns type=='icon')."""
    boxes = json.loads(filled_path.read_text())
    return [(b["role"], b["label"].split(":", 1)[1].strip())
            for b in boxes if b["type"] == "decor" and b.get("label")]


def _generate_decors_cuda(card_id: int) -> None:
    """Generate the translucent corner illustrations on the local GPU, reusing
    the FLUX.1-schnell pipe already loaded by stage_icon_jobs's icon pass."""
    import torch
    import generate_icons_04_schnell as gis
    p = _paths(card_id)
    jobs = _decor_jobs(p["filled"])
    if not jobs:
        return
    pipe = gis.get_pipeline()
    prompts = [f"{desc}, {DECOR_STYLE}" for _, desc in jobs]
    gens = [torch.Generator("cuda").manual_seed(gis.SEED + 100 + i) for i in range(len(jobs))]
    imgs = pipe(prompt=prompts, height=gis.GEN_RES, width=gis.GEN_RES,
                num_inference_steps=gis.STEPS, guidance_scale=0.0, generator=gens).images
    for (role, _), img in zip(jobs, imgs):
        img.save(p["icon_dir"] / f"card_{card_id:02d}_{role}.png")
    print(f"generated {len(jobs)} corner decors -> {p['icon_dir']}")


def stage_icon_jobs(card_id: int, backend: str = "handoff") -> None:
    p = _paths(card_id)
    jobs = load_icon_jobs(p["filled"])
    p["icon_jobs"].write_text(json.dumps(jobs, indent=2))
    print(f"saved {p['icon_jobs']}  ({len(jobs)} icon jobs)")

    if backend == "mflux":
        import generate_icons_mflux as gim
        p["icon_dir"].mkdir(parents=True, exist_ok=True)
        total = 0.0
        for i, (role, desc) in enumerate(jobs, 1):
            prompt = gim.prompt_for(role, desc)
            out = p["icon_dir"] / f"card_{card_id:02d}_{role}.png"
            dt = gim.gen_one(prompt, out, seed=gim.SEED + i)
            total += dt
            print(f"  [{i}/{len(jobs)}] {role} ({desc!r}) -> {out}  ({dt:.1f}s)")
        print(f"done: {len(jobs)} icons in {total:.1f}s (local mflux/schnell)")
        return

    if backend == "cuda":
        import generate_icons_04_schnell as gis
        gis.generate_icons(jobs, p["icon_dir"], f"{card_id:02d}")
        _generate_decors_cuda(card_id)   # the two translucent corner scenes
        return

    print("\n>>> MANUAL HANDOFF: copy generate_icons_04_schnell.py + "
          f"{p['filled'].name} to the GPU-cloud box, then run there:\n"
          f"    python generate_icons_04_schnell.py --boxes {p['filled'].name} "
          f"--out-dir icons --card-id {card_id:02d}\n"
          f"then copy icons/card_{card_id:02d}_*.png back into {p['icon_dir']}/\n"
          f"    (also generate the 2 side_decor_* corner scenes -- see DECOR_STYLE) <<<\n")


def stage_composite(card_id: int, background: Path) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_hub.composite_hub(boxes, background, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_hub.render_text_hub(p["composited"], p["filled"], p["final"])
    return p["final"]


def stage_composite_and_render(card_id: int, background: Path) -> Path:
    stage_composite(card_id, background)
    return stage_render(card_id)


def _draft_composite_and_render(card_id: int, background: Path) -> Path | None:
    """Best-effort preview pass, run concurrently with icon-jobs -- an icon
    file can be mid-write on disk (exists() true, contents truncated) when
    this reads it, so tolerate failures; the final pass re-does this once
    icon-jobs has finished and isn't racing anyone."""
    try:
        return stage_composite_and_render(card_id, background)
    except Exception as e:
        print(f"[draft] composite/render skipped ({e}); will retry after icon-jobs finishes")
        return None


def _write_manifest(card_id: int, fill_result: dict, background: Path) -> dict:
    p = _paths(card_id)
    manifest = {**fill_result, "background": str(background)}
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--stage", required=True,
                     choices=["geometry", "preview", "fill", "background",
                              "icon-jobs", "composite", "render", "all"])
    ap.add_argument("--icon-backend", default="handoff", choices=["handoff", "mflux", "cuda"],
                     help="handoff: dump jobs + GPU-cloud instructions (default). "
                          "mflux: generate icons locally via mflux-generate/schnell. "
                          "cuda: generate icons in-process via FLUX.1-schnell on this box's GPU.")
    ap.add_argument("--facts-json", type=Path, default=None,
                     help="load the card straight from an infographic_pipeline facts.json "
                          "(matched by infographics[].index == --facts-index) instead of "
                          "infograph_plan_v3.json; --card-id still only picks the output tag")
    ap.add_argument("--facts-index", type=int, default=None,
                     help="1-based infographics[].index to pull from --facts-json")
    args = ap.parse_args()

    card = (load_card_from_facts_json(args.facts_index, args.facts_json)
            if args.facts_json else None)

    if args.stage == "geometry":
        import hub_geometry
        hub_geometry.__name__  # module already self-checks on import via __main__ guard
        print("run `python hub_geometry.py` directly for the geometry self-check.")
        return

    if args.stage == "preview":
        stage_preview()
        return

    if args.stage == "fill":
        stage_fill(args.card_id, card)
        return

    if args.stage == "background":
        stage_background(args.card_id, {}, card)
        return

    if args.stage == "icon-jobs":
        stage_icon_jobs(args.card_id, args.icon_backend)
        return

    if args.stage == "composite":
        p = _paths(args.card_id)
        manifest = json.loads(p["manifest"].read_text()) if p["manifest"].exists() else {}
        bg = Path(manifest["background"]) if "background" in manifest else None
        if bg is None:
            raise SystemExit("no background recorded yet -- run --stage background first")
        stage_composite(args.card_id, bg)
        return

    if args.stage == "render":
        stage_render(args.card_id)
        return

    if args.stage == "all":
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fill_future = ex.submit(stage_fill, args.card_id, card)
            bg_future = ex.submit(stage_background, args.card_id, {}, card)
            fill_result = fill_future.result()
            bg = bg_future.result()
        _write_manifest(args.card_id, fill_result, bg)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            icon_jobs_future = ex.submit(stage_icon_jobs, args.card_id, args.icon_backend)
            draft_future = ex.submit(_draft_composite_and_render, args.card_id, bg)
            icon_jobs_future.result()
            draft_future.result()

        # cheap final pass: bakes in whatever icon-jobs just produced
        out = stage_composite_and_render(args.card_id, bg)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
