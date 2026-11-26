"""Orchestrate the full timeline+stats+chart+banner pipeline for one card.
Mirrors run_hub_pipeline.py's structure and stages.

Stages:
  preview    - render the N=6 bbox wireframe, both bare and overlaid on the
               ribbon asset (CHECKPOINT: look at these before trusting `fill`)
  fill       - facts -> content (fill_timeline_content.py), using card's
               facts from infograph_plan_v3.json -> card_{id}_timeline_boxes_filled.json
               + card_{id}_graph_data.json
  background - VLM picks a background (pick_background.py) -> recorded in
               the manifest
  chart      - render the matplotlib bar chart (generate_chart.py) from the
               fill stage's graph_data, colored to match the chosen
               background's accent
  icons      - generate icons locally via mflux (or dump a GPU-cloud handoff
               manifest, matching run_hub_pipeline.py's --icon-backend)
  decor      - generate the wide translucent top-right illustration
               (generate_decor.py); same backend gate as `icons`
  composite  - background + ribbon asset + milestone/stat/banner icons +
               chart paste + translucent decor (composite_timeline.py)
  render     - draw the actual text into every box (render_text_timeline.py)
  all        - {fill, background in parallel} -> {chart, icons+decor, draft
               composite+render in parallel} -> final composite+render
               (bakes in whatever chart/icons just produced; cheap re-run)
               (does NOT include the preview checkpoint -- run that
               separately first and confirm before using `all`/`fill`)

  python schnell/run_timeline_pipeline.py --card-id 0 --stage all --icon-backend mflux
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import composite_timeline
import fill_timeline_content
import preview_timeline_bboxes
import render_text_timeline

TIMELINE_DIR = Path(__file__).parent
SCHNELL_DIR = TIMELINE_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
import pick_background  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs  # noqa: E402


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": TIMELINE_DIR / f"card_{tag}_timeline_boxes_filled.json",
        "graph_data": TIMELINE_DIR / f"card_{tag}_graph_data.json",
        "manifest": TIMELINE_DIR / f"card_{tag}_timeline_pipeline_manifest.json",
        "icon_jobs": TIMELINE_DIR / f"card_{tag}_timeline_icon_jobs.json",
        "chart": TIMELINE_DIR / f"card_{tag}_chart.png",
        "icon_dir": REPO_ROOT / "icons",
        # composite_timeline looks for the decor inside icon_dir under this exact
        # name, so keep the two in step
        "decor": REPO_ROOT / "icons" / f"card_{tag}_header_decor.png",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_timeline_composited.png",
        "final": REPO_ROOT / f"card_{tag}_timeline_final.png",
    }


def stage_preview() -> None:
    preview_timeline_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/timeline_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int, card: dict | None = None) -> dict:
    p = _paths(card_id)
    if card is None:
        card = fill_timeline_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    boxes, graph_data = fill_timeline_content.fill_timeline_content(
        card["facts"], card["key_stat"], card["topic"])
    p["filled"].write_text(json.dumps(boxes, indent=2))
    p["graph_data"].write_text(json.dumps(graph_data, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("timeline_icon_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n} timeline steps)")
    print(f"saved {p['graph_data']}")
    return {"topic": card["topic"], "n_steps": n}


def stage_background(card_id: int, manifest: dict, card: dict | None = None) -> Path:
    p = _paths(card_id)
    if card is None:
        card = fill_timeline_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    bg_path = pick_background.pick_background(card["topic"])
    manifest["background"] = str(bg_path)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return bg_path


def stage_chart(card_id: int, background: Path) -> Path:
    from generate_chart import generate_chart
    p = _paths(card_id)
    graph_data = json.loads(p["graph_data"].read_text())
    color = composite_timeline._ICON_COLOR
    generate_chart(graph_data["title"], graph_data["categories"], graph_data["values"],
                    p["chart"], color=color)
    print(f"saved {p['chart']}")
    return p["chart"]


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


def stage_decor(card_id: int, backend: str = "handoff") -> Path | None:
    """Diffuse the top-right translucent illustration (role header_decor).

    Runs on FLUX.1-schnell like the icons, but as its own call: it is a wide
    scene, not a square centered object, so it cannot join the icon batch."""
    from generate_decor import generate_card_decor

    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    if backend != "cuda":
        print("\n>>> MANUAL HANDOFF: on the GPU box, run generate_decor.py's "
              f"generate_card_decor() for card {card_id:02d} and copy the "
              f"card_*_header_decor.png / card_*_banner_decor.png into "
              f"{p['icon_dir']}/ <<<\n")
        return None

    written = generate_card_decor(boxes, p["icon_dir"], f"{card_id:02d}")
    return written[0] if written else None


def _gpu_images(card_id: int, backend: str) -> None:
    """Icons then decor, SEQUENTIALLY. Both run on the one FLUX.1-schnell
    pipeline, and concurrent pipe(...) calls from two threads against a single
    diffusers pipeline are not safe -- so these must not be separate futures."""
    stage_icons(card_id, backend)
    stage_decor(card_id, backend)


def stage_composite(card_id: int, background: Path, chart: Path) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_timeline.composite_timeline(
        boxes, background, chart, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_timeline.render_text_timeline(p["composited"], p["filled"], p["final"])
    return p["final"]


def stage_composite_and_render(card_id: int, background: Path, chart: Path) -> Path:
    stage_composite(card_id, background, chart)
    return stage_render(card_id)


def _draft_composite_and_render(card_id: int, background: Path, chart: Path) -> Path | None:
    """Best-effort preview pass, run concurrently with chart/icons -- a chart
    or icon file can be mid-write on disk (exists() true, contents truncated)
    when this reads it, so tolerate failures; the final pass re-does this
    once chart/icons have finished and isn't racing anyone."""
    try:
        return stage_composite_and_render(card_id, background, chart)
    except Exception as e:
        print(f"[draft] composite/render skipped ({e}); will retry after chart/icons finish")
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
                     choices=["preview", "fill", "background", "chart",
                              "icons", "decor", "composite", "render", "all"])
    ap.add_argument("--icon-backend", default="handoff", choices=["handoff", "mflux", "cuda"])
    ap.add_argument("--facts-json", type=Path, default=None,
                     help="load the card straight from an infographic_pipeline facts.json "
                          "(matched by infographics[].index == --facts-index) instead of "
                          "infograph_plan_v3.json; --card-id still only picks the output tag")
    ap.add_argument("--facts-index", type=int, default=None,
                     help="1-based infographics[].index to pull from --facts-json")
    args = ap.parse_args()

    card = (load_card_from_facts_json(args.facts_index, args.facts_json)
            if args.facts_json else None)

    if args.stage == "preview":
        stage_preview()
        return
    if args.stage == "fill":
        stage_fill(args.card_id, card)
        return
    if args.stage == "background":
        stage_background(args.card_id, {}, card)
        return
    if args.stage == "chart":
        p = _paths(args.card_id)
        manifest = json.loads(p["manifest"].read_text()) if p["manifest"].exists() else {}
        bg = Path(manifest["background"]) if "background" in manifest else None
        if bg is None:
            raise SystemExit("no background recorded yet -- run --stage background first")
        stage_chart(args.card_id, bg)
        return
    if args.stage == "icons":
        stage_icons(args.card_id, args.icon_backend)
        return
    if args.stage == "decor":
        stage_decor(args.card_id, args.icon_backend)
        return
    if args.stage == "composite":
        p = _paths(args.card_id)
        manifest = json.loads(p["manifest"].read_text()) if p["manifest"].exists() else {}
        bg = Path(manifest["background"]) if "background" in manifest else None
        if bg is None:
            raise SystemExit("no background recorded yet -- run --stage background first")
        stage_composite(args.card_id, bg, p["chart"])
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

        p = _paths(args.card_id)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            chart_future = ex.submit(stage_chart, args.card_id, bg)
            icons_future = ex.submit(_gpu_images, args.card_id, args.icon_backend)
            draft_future = ex.submit(_draft_composite_and_render, args.card_id, bg, p["chart"])
            chart = chart_future.result()
            icons_future.result()
            draft_future.result()

        # cheap final pass: bakes in whatever chart/icons just produced
        out = stage_composite_and_render(args.card_id, bg, chart)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
