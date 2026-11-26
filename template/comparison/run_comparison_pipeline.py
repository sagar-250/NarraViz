"""Orchestrate the full two-column comparison+VS+stats+3-chart+banner
pipeline for one card. Mirrors run_timeline_pipeline.py's structure and
stages.

Stages:
  preview    - render bbox-only previews for N=3,4,5,6 + hand-placed
               reference (CHECKPOINT: look at these before trusting `fill`)
  fill       - facts -> content (fill_comparison_content.py), using card's
               facts from infograph_plan_v3.json ->
               card_{id}_comparison_boxes_filled.json +
               card_{id}_comparison_chart_data.json
  background - VLM picks a background (pick_background.py) -> recorded in
               the manifest
  chart      - render the 3 chart images (generate_chart.py): a growth
               before/after visual for graph_0, and 2 plain bar charts
               (no embedded title, since this template has separate
               chart_title_k boxes) for graph_1/graph_2 -- all colored with
               composite_comparison.LEFT_COLOR, the same fixed teal used for
               icons/underlines in this template (matches generate_card_
               klein9b_full.py's own chart-color choice)
  icons      - generate icons locally via mflux (or dump a GPU-cloud handoff
               manifest, matching run_timeline_pipeline.py --icon-backend)
  composite  - background + left-column spine + plain column/row icons +
               stat/banner badges + 3-chart paste (composite_comparison.py)
  render     - draw the actual text into every box (render_text_comparison.py)
  all        - {fill, background in parallel} -> {chart, icons, draft
               composite+render in parallel} -> final composite+render
               (bakes in whatever chart/icons just produced; cheap re-run)
               (does NOT include the preview checkpoint -- run that
               separately first and confirm before using `all`/`fill`)

  python schnell/run_comparison_pipeline.py --card-id 3 --stage all --icon-backend mflux
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import composite_comparison
import fill_comparison_content
import preview_comparison_bboxes
import render_text_comparison

COMPARISON_DIR = Path(__file__).parent
SCHNELL_DIR = COMPARISON_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
import pick_background  # noqa: E402
from card_facts import load_card_from_facts_json  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs  # noqa: E402


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": COMPARISON_DIR / f"card_{tag}_comparison_boxes_filled.json",
        "chart_data": COMPARISON_DIR / f"card_{tag}_comparison_chart_data.json",
        "manifest": COMPARISON_DIR / f"card_{tag}_comparison_pipeline_manifest.json",
        "icon_jobs": COMPARISON_DIR / f"card_{tag}_comparison_icon_jobs.json",
        "chart_0": COMPARISON_DIR / f"card_{tag}_graph_0.png",
        "chart_1": COMPARISON_DIR / f"card_{tag}_graph_1.png",
        "chart_2": COMPARISON_DIR / f"card_{tag}_graph_2.png",
        "icon_dir": REPO_ROOT / "icons",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_comparison_composited.png",
        "final": REPO_ROOT / f"card_{tag}_comparison_final.png",
    }


def stage_preview() -> None:
    preview_comparison_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/comparison_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int, card: dict | None = None) -> dict:
    p = _paths(card_id)
    if card is None:
        card = fill_comparison_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    boxes, chart_data = fill_comparison_content.fill_comparison_content(
        card["facts"], card["key_stat"], card["topic"])
    p["filled"].write_text(json.dumps(boxes, indent=2))
    p["chart_data"].write_text(json.dumps(chart_data, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("left_row_marker_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n} rows)")
    print(f"saved {p['chart_data']}")
    return {"topic": card["topic"], "n_rows": n}


def stage_background(card_id: int, manifest: dict, card: dict | None = None) -> Path:
    p = _paths(card_id)
    if card is None:
        card = fill_comparison_content.load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    bg_path = pick_background.pick_background(card["topic"])
    manifest["background"] = str(bg_path)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return bg_path


def stage_chart(card_id: int, background: Path) -> dict:
    from generate_chart import generate_chart, generate_growth_chart
    p = _paths(card_id)
    chart_data = json.loads(p["chart_data"].read_text())
    color = composite_comparison.LEFT_COLOR

    growth = chart_data["growth"]
    generate_growth_chart(growth["before_value"], growth["after_value"],
                           growth["before_label"], growth["after_label"],
                           growth["delta_label"], p["chart_0"], color=color)

    chart_paths = {"graph_0": p["chart_0"]}
    for k, bc in enumerate(chart_data["bars"], start=1):
        out = p[f"chart_{k}"]
        generate_chart("", bc["categories"], bc["values"], out,
                        width_px=323, height_px=136, color=color)
        chart_paths[f"graph_{k}"] = out

    print(f"saved {p['chart_0']}, {chart_paths.get('graph_1')}, {chart_paths.get('graph_2')}")
    return chart_paths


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


def stage_composite(card_id: int, background: Path, chart_paths: dict) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_comparison.composite_comparison(
        boxes, background, chart_paths, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_comparison.render_text_comparison(p["composited"], p["filled"], p["final"])
    return p["final"]


def stage_composite_and_render(card_id: int, background: Path, chart_paths: dict) -> Path:
    stage_composite(card_id, background, chart_paths)
    return stage_render(card_id)


def _draft_composite_and_render(card_id: int, background: Path, chart_paths: dict) -> Path | None:
    """Best-effort preview pass, run concurrently with chart/icons -- a chart
    or icon file can be mid-write on disk (exists() true, contents truncated)
    when this reads it, so tolerate failures; the final pass re-does this
    once chart/icons have finished and isn't racing anyone."""
    try:
        return stage_composite_and_render(card_id, background, chart_paths)
    except Exception as e:
        print(f"[draft] composite/render skipped ({e}); will retry after chart/icons finish")
        return None


def _expected_chart_paths(card_id: int) -> dict:
    p = _paths(card_id)
    return {"graph_0": p["chart_0"], "graph_1": p["chart_1"], "graph_2": p["chart_2"]}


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
                              "icons", "composite", "render", "all"])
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
    if args.stage == "composite":
        p = _paths(args.card_id)
        manifest = json.loads(p["manifest"].read_text()) if p["manifest"].exists() else {}
        bg = Path(manifest["background"]) if "background" in manifest else None
        if bg is None:
            raise SystemExit("no background recorded yet -- run --stage background first")
        stage_composite(args.card_id, bg, _expected_chart_paths(args.card_id))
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

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            chart_future = ex.submit(stage_chart, args.card_id, bg)
            icons_future = ex.submit(stage_icons, args.card_id, args.icon_backend)
            draft_future = ex.submit(_draft_composite_and_render, args.card_id, bg,
                                      _expected_chart_paths(args.card_id))
            chart_paths = chart_future.result()
            icons_future.result()
            draft_future.result()

        # cheap final pass: bakes in whatever chart/icons just produced
        out = stage_composite_and_render(args.card_id, bg, chart_paths)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
