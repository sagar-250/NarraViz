"""Orchestrate the tree (branching-milestone-timeline) template pipeline for
one card. Mirrors run_timeline_pipeline.py's stage structure, minus the chart
stage (this archetype has no chart) and the decor stage (its visual interest
comes from the branching icons, not a corner-scene wash). Calibrated from
card_05.png via Gemini Robotics-ER 1.6 -- see tree_geometry.py.

Stages:
  geometry   - run tree_geometry.py directly for the overlap self-check
  preview    - bbox wireframes for a few children_counts configs + the
               hand-placed card_05 reference (CHECKPOINT: look before trusting)
  fill       - facts -> content (fill_tree_content.py), from a card's facts in
               infograph_plan_v3.json (or --facts-json/--facts-index) ->
               card_{id}_tree_boxes_filled.json
  background - VLM picks a background (pick_background.py) -> manifest
  icons      - generate icons locally via mflux / cuda (or dump a GPU handoff)
  composite  - background + timeline spine + elbow connectors + natural-color
               icon pastes + numbered badge + banner band (composite_tree.py)
  render     - draw the actual text into every box (render_text_tree.py)
  all        - {fill, background in parallel} -> {icons, draft composite+render
               in parallel} -> final composite+render (does NOT include the
               preview checkpoint -- run that separately first)

  python run_tree_pipeline.py --card-id 0 --stage all --icon-backend mflux
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import composite_tree
import fill_tree_content
import preview_tree_bboxes
import render_text_tree

TREE_DIR = Path(__file__).parent
TEMPLATE_DIR = TREE_DIR.parent
REPO_ROOT = TEMPLATE_DIR.parent

sys.path.insert(0, str(TEMPLATE_DIR / "common"))
import pick_background  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs  # noqa: E402


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": TREE_DIR / f"card_{tag}_tree_boxes_filled.json",
        "manifest": TREE_DIR / f"card_{tag}_tree_pipeline_manifest.json",
        "icon_jobs": TREE_DIR / f"card_{tag}_tree_icon_jobs.json",
        "icon_dir": REPO_ROOT / "icons",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_tree_composited.png",
        "final": REPO_ROOT / f"card_{tag}_tree_final.png",
    }


def stage_preview() -> None:
    preview_tree_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/tree_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int, card: dict | None = None) -> dict:
    p = _paths(card_id)
    if card is None:
        card = fill_tree_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    boxes = fill_tree_content.fill_tree_content(card["facts"], card["key_stat"], card["topic"])
    p["filled"].write_text(json.dumps(boxes, indent=2))
    n_steps = sum(1 for b in boxes if b["role"].startswith("step_icon_"))
    n_children = sum(1 for b in boxes if b["role"].startswith("child_icon_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n_steps} steps, {n_children} children)")
    return {"topic": card["topic"], "n_steps": n_steps, "n_children": n_children}


def stage_background(card_id: int, manifest: dict, card: dict | None = None) -> Path:
    p = _paths(card_id)
    if card is None:
        card = fill_tree_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    bg_path = pick_background.pick_background(card["topic"])
    manifest["background"] = str(bg_path)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return bg_path


def stage_icons(card_id: int, backend: str = "handoff") -> None:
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
        return

    print("\n>>> MANUAL HANDOFF: copy generate_icons_04_schnell.py + "
          f"{p['filled'].name} to the GPU-cloud box, then run there:\n"
          f"    python generate_icons_04_schnell.py --boxes {p['filled'].name} "
          f"--out-dir icons --card-id {card_id:02d}\n"
          f"then copy icons/card_{card_id:02d}_*.png back into {p['icon_dir']}/ <<<\n")


def stage_composite(card_id: int, background: Path) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_tree.composite_tree(
        boxes, background, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_tree.render_text_tree(p["composited"], p["filled"], p["final"])
    return p["final"]


def stage_composite_and_render(card_id: int, background: Path) -> Path:
    stage_composite(card_id, background)
    return stage_render(card_id)


def _draft_composite_and_render(card_id: int, background: Path) -> Path | None:
    """Best-effort preview pass, run concurrently with icon-gen -- an icon
    file can be mid-write on disk (exists() true, contents truncated) when
    this reads it, so tolerate failures; the final pass re-does this once
    icon-gen has finished and isn't racing anyone."""
    try:
        return stage_composite_and_render(card_id, background)
    except Exception as e:
        print(f"[draft] composite/render skipped ({e}); will retry after icons finish")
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
                              "icons", "composite", "render", "all"])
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
        print("run `python tree_geometry.py` directly for the geometry self-check.")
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
    if args.stage == "icons":
        stage_icons(args.card_id, args.icon_backend)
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
            icons_future = ex.submit(stage_icons, args.card_id, args.icon_backend)
            draft_future = ex.submit(_draft_composite_and_render, args.card_id, bg)
            icons_future.result()
            draft_future.result()

        out = stage_composite_and_render(args.card_id, bg)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
