"""Orchestrate the full boustrophedon numbered-cycle ("seq") pipeline for one
card. Mirrors run_hero_pipeline.py's/run_hub_pipeline.py's structure and
stages. Two differences from every other archetype: (1) content comes from
_demo_seq_facts.py (a standalone literary demo, not infograph_plan_v3.json --
see fill_seq_content.py's docstring), so stage_fill/stage_background take no
--card-id-driven facts lookup; (2) icon-jobs covers both type=="icon" (plain
standalone generation, generate_icons_04_schnell.load_icon_jobs) and
type=="photo" boxes (load_photo_jobs -- on the GPU-cloud/handoff backend
these are inpainted directly into the chosen background via Flux2 Klein's
inpaint checkpoint, so they need `background` from stage_background; the
local mflux backend still uses the older standalone-generate treatment), and
composite pastes photos as full-color crops instead of tinted icons.

Stages:
  preview    - render bbox-only previews for N=6,7,8 + the Robotics-ER
               reference (CHECKPOINT: look at these before trusting `fill`)
  fill       - beats -> content (fill_seq_content.py) -> card_{id}_seq_boxes_filled.json
  background - VLM picks a background (pick_background.py) -> recorded in
               the manifest (required before icon-jobs, since photo boxes
               inpaint into it)
  icon-jobs  - dump icon+photo jobs (GPU-cloud handoff, photos inpainted via
               Flux2 Klein) or generate locally via mflux (--icon-backend
               mflux, photos still standalone-generated + cover_crop)
  composite  - background + node icons + boustrophedon arrows + photo crops
               (composite_seq.py)
  render     - draw the actual text into every box (render_text_seq.py)
  all        - fill -> background -> icon-jobs -> composite -> render
               (does NOT include the preview checkpoint -- run that
               separately first and confirm before using `all`/`fill`)

  python schnell/seq/run_seq_pipeline.py --card-id 0 --stage all --icon-backend mflux
"""
import argparse
import json
import sys
from pathlib import Path

import composite_seq
import fill_seq_content
import render_text_seq

SEQ_DIR = Path(__file__).parent
SCHNELL_DIR = SEQ_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
import pick_background  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs, load_photo_jobs  # noqa: E402

import _demo_seq_facts as facts  # noqa: E402


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": SEQ_DIR / f"card_{tag}_seq_boxes_filled.json",
        "manifest": SEQ_DIR / f"card_{tag}_seq_pipeline_manifest.json",
        "icon_jobs": SEQ_DIR / f"card_{tag}_seq_icon_jobs.json",
        "icon_dir": REPO_ROOT / "icons",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_seq_composited.png",
        "final": REPO_ROOT / f"card_{tag}_seq_final.png",
    }


def stage_preview() -> None:
    import preview_seq_bboxes
    preview_seq_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/seq_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int) -> dict:
    p = _paths(card_id)
    boxes = fill_seq_content.fill_seq_content(
        facts.BEATS, facts.TOPIC, facts.KICKER, facts.HEADER_PHOTO_DESC,
        facts.FOOTER_HEADING_FACT, facts.FOOTER_TEXT_FACT, facts.FOOTER_PHOTO_DESCS,
    )
    p["filled"].write_text(json.dumps(boxes, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("node_badge_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n} nodes)")
    return {"topic": facts.TOPIC, "n_nodes": n}


def stage_background(card_id: int, manifest: dict) -> Path:
    p = _paths(card_id)
    bg_path = pick_background.pick_background(facts.TOPIC)
    manifest["background"] = str(bg_path)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return bg_path


def stage_icon_jobs(card_id: int, backend: str = "handoff", background: Path | None = None) -> None:
    p = _paths(card_id)
    jobs = load_icon_jobs(p["filled"])
    photo_jobs = load_photo_jobs(p["filled"])
    if photo_jobs and background is None:
        raise SystemExit("no background recorded yet -- run --stage background first "
                          "(photo boxes are inpainted directly into it)")
    p["icon_jobs"].write_text(json.dumps({"icons": jobs, "photos": photo_jobs}, indent=2))
    print(f"saved {p['icon_jobs']}  ({len(jobs)} icon jobs, {len(photo_jobs)} photo jobs)")

    if backend == "mflux":
        # local mflux/schnell path stays on the old standalone-square-generate +
        # cover_crop treatment for photos (composite_seq.py) -- the inpainting
        # path below is cloud-GPU/diffusers only, per the "GPU diff model" ask.
        import generate_icons_mflux as gim
        p["icon_dir"].mkdir(parents=True, exist_ok=True)
        total = 0.0
        for i, (role, desc) in enumerate(jobs, 1):
            prompt = gim.prompt_for(role, desc)
            out = p["icon_dir"] / f"card_{card_id:02d}_{role}.png"
            dt = gim.gen_one(prompt, out, seed=gim.SEED + i)
            total += dt
            print(f"  [{i}/{len(jobs)}] {role} ({desc!r}) -> {out}  ({dt:.1f}s)")
        for i, (role, desc, _box_2d) in enumerate(photo_jobs, 1):
            prompt = gim.prompt_for(role, desc)
            out = p["icon_dir"] / f"card_{card_id:02d}_{role}.png"
            dt = gim.gen_one(prompt, out, seed=gim.SEED + 500 + i)
            total += dt
            print(f"  [photo {i}/{len(photo_jobs)}] {role} ({desc!r}) -> {out}  ({dt:.1f}s)")
        print(f"done: {len(jobs)} icons + {len(photo_jobs)} photos in {total:.1f}s (local mflux/schnell)")
        return

    bg_arg = f"--background {background.name} " if background else ""
    bg_copy = f" + {background.name}" if background else ""
    print("\n>>> MANUAL HANDOFF: copy generate_icons_04_schnell.py + "
          f"{p['filled'].name}{bg_copy} to the GPU-cloud box, then run there:\n"
          f"    python generate_icons_04_schnell.py --boxes {p['filled'].name} "
          f"{bg_arg}--out-dir icons --card-id {card_id:02d}\n"
          f"then copy icons/card_{card_id:02d}_*.png back into {p['icon_dir']}/ <<<\n"
          f"(photo-type boxes are inpainted directly into the background you copy over "
          f"via Flux2 Klein's inpaint checkpoint; icon-type boxes are generated "
          f"standalone as before)\n")


def stage_composite(card_id: int, background: Path) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_seq.composite_seq(boxes, background, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_seq.render_text_seq(p["composited"], p["filled"], p["final"])
    return p["final"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--stage", required=True,
                     choices=["preview", "fill", "background", "icon-jobs",
                              "composite", "render", "all"])
    ap.add_argument("--icon-backend", default="handoff", choices=["handoff", "mflux"])
    args = ap.parse_args()

    if args.stage == "preview":
        stage_preview()
        return
    if args.stage == "fill":
        stage_fill(args.card_id)
        return
    if args.stage == "background":
        stage_background(args.card_id, {})
        return
    if args.stage == "icon-jobs":
        p = _paths(args.card_id)
        manifest = json.loads(p["manifest"].read_text()) if p["manifest"].exists() else {}
        bg = Path(manifest["background"]) if "background" in manifest else None
        stage_icon_jobs(args.card_id, args.icon_backend, bg)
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
        manifest = stage_fill(args.card_id)
        bg = stage_background(args.card_id, manifest)
        stage_icon_jobs(args.card_id, args.icon_backend, bg)
        stage_composite(args.card_id, bg)
        out = stage_render(args.card_id)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
