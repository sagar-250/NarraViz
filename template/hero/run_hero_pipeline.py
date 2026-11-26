"""Orchestrate the full title+numbered-spoke-row hero pipeline for one card.
Mirrors run_comparison_pipeline.py's/run_hub_pipeline.py's structure and
stages -- lighter weight than either: no chart stage (no charts in this
archetype) and no draw_arrows step (spokes are a plain linear row, not a
radial hub, so there's nothing to connect).

Stages:
  preview    - render bbox-only previews for N=3,4,5,6 + the Robotics-ER
               reference (CHECKPOINT: look at these before trusting `fill`)
  fill       - facts -> content (fill_hero_content.py), using card's facts
               from infograph_plan_v3.json -> card_{id}_hero_boxes_filled.json
  background - VLM picks a background (pick_background.py) -> recorded in
               the manifest
  icon-jobs  - dump icon jobs (GPU-cloud handoff) or generate locally via
               mflux (--icon-backend mflux)
  composite  - background + spoke icon paste (composite_hero.py)
  render     - draw the actual text into every box (render_text_hero.py)
  all        - fill -> background -> icon-jobs -> composite -> render
               (does NOT include the preview checkpoint -- run that
               separately first and confirm before using `all`/`fill`)

  python schnell/hero/run_hero_pipeline.py --card-id 5 --stage all --icon-backend mflux
"""
import argparse
import json
import sys
from pathlib import Path

import composite_hero
import fill_hero_content
import render_text_hero

HERO_DIR = Path(__file__).parent
SCHNELL_DIR = HERO_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
import pick_background  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs  # noqa: E402


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": HERO_DIR / f"card_{tag}_hero_boxes_filled.json",
        "manifest": HERO_DIR / f"card_{tag}_hero_pipeline_manifest.json",
        "icon_jobs": HERO_DIR / f"card_{tag}_hero_icon_jobs.json",
        "icon_dir": REPO_ROOT / "icons",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_hero_composited.png",
        "final": REPO_ROOT / f"card_{tag}_hero_final.png",
    }


def stage_preview() -> None:
    import preview_hero_bboxes
    preview_hero_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/hero_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int) -> dict:
    p = _paths(card_id)
    card = fill_hero_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    boxes = fill_hero_content.fill_hero_content(card["facts"], card["key_stat"], card["topic"])
    p["filled"].write_text(json.dumps(boxes, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("spoke_badge_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n} spokes)")
    return {"topic": card["topic"], "n_spokes": n}


def stage_background(card_id: int, manifest: dict) -> Path:
    p = _paths(card_id)
    card = fill_hero_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    bg_path = pick_background.pick_background(card["topic"])
    manifest["background"] = str(bg_path)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return bg_path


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

    print("\n>>> MANUAL HANDOFF: copy generate_icons_04_schnell.py + "
          f"{p['filled'].name} to the GPU-cloud box, then run there:\n"
          f"    python generate_icons_04_schnell.py --boxes {p['filled'].name} "
          f"--out-dir icons --card-id {card_id:02d}\n"
          f"then copy icons/card_{card_id:02d}_*.png back into {p['icon_dir']}/ <<<\n")


def stage_composite(card_id: int, background: Path) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_hero.composite_hero(boxes, background, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_hero.render_text_hero(p["composited"], p["filled"], p["final"])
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
        manifest = stage_fill(args.card_id)
        bg = stage_background(args.card_id, manifest)
        stage_icon_jobs(args.card_id, args.icon_backend)
        stage_composite(args.card_id, bg)
        out = stage_render(args.card_id)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
