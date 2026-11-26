"""Orchestrate the full KPI-dashboard pipeline (title block + N-step process
row + line/donut chart pair + 3x2 stat grid + footer banner) for one card.
Mirrors run_comparison_pipeline.py's structure and stages.

Stages:
  preview    - render the N=6 bbox wireframe (CHECKPOINT: look at it before
               trusting `fill`)
  fill       - facts -> content (fill_dashboard_content.py), using card's
               facts from infograph_plan_v3.json ->
               card_{id}_dashboard_boxes_filled.json +
               card_{id}_dashboard_chart_data.json
  background - VLM picks a background (pick_background.py) -> recorded in
               the manifest
  chart      - render the 2 chart images (generate_chart.py): a line chart
               for graph_0 and a second chart for graph_1 whose type (donut,
               bar, or growth-comparison -- picked per-card by
               fill_dashboard_content._pick_chart_type, not always donut)
               dictates which generate_*_chart function is called, both
               colored with composite_dashboard._ICON_COLOR, the same fixed
               purple used for every icon/badge/heading in this template (a
               donut's 3-slice colors come from composite_dashboard.DONUT_COLORS,
               the same list the compositor uses for its legend swatches --
               kept as one shared constant so slice colors and legend dots
               can never drift apart)
  icons      - generate icons locally via mflux/cuda (or dump a GPU-cloud
               handoff manifest, matching run_comparison_pipeline.py --icon-backend)
  decor      - generate the two translucent closing-banner bookend washes
               (generate_decor.py); same backend gate as `icons`
  composite  - background + ribbon asset + step/stat icons + legend swatches +
               chart paste + translucent banner decor (composite_dashboard.py)
  render     - draw the actual text into every box (render_text_dashboard.py)
  all        - fill -> background -> chart -> icons -> decor -> composite ->
               render (does NOT include the preview checkpoint -- run that
               separately first and confirm before using `all`/`fill`)

  python schnell/dashboard/run_dashboard_pipeline.py --card-id 3 --stage all --icon-backend mflux
"""
import argparse
import json
import sys
from pathlib import Path

import composite_dashboard
import fill_dashboard_content
import preview_dashboard_bboxes
import render_text_dashboard

DASHBOARD_DIR = Path(__file__).parent
SCHNELL_DIR = DASHBOARD_DIR.parent
REPO_ROOT = SCHNELL_DIR.parent

sys.path.insert(0, str(SCHNELL_DIR / "common"))
import pick_background  # noqa: E402
from card_facts import load_card_facts  # noqa: E402
from generate_icons_04_schnell import load_icon_jobs  # noqa: E402


def _paths(card_id: int):
    tag = f"{card_id:02d}"
    return {
        "filled": DASHBOARD_DIR / f"card_{tag}_dashboard_boxes_filled.json",
        "chart_data": DASHBOARD_DIR / f"card_{tag}_dashboard_chart_data.json",
        "manifest": DASHBOARD_DIR / f"card_{tag}_dashboard_pipeline_manifest.json",
        "icon_jobs": DASHBOARD_DIR / f"card_{tag}_dashboard_icon_jobs.json",
        "chart_0": DASHBOARD_DIR / f"card_{tag}_graph_0.png",
        "chart_1": DASHBOARD_DIR / f"card_{tag}_graph_1.png",
        "icon_dir": REPO_ROOT / "icons",
        # composite_dashboard looks for the banner decor inside icon_dir under
        # this exact name, so keep the two in step
        "decor": REPO_ROOT / "icons" / f"card_{tag}_banner_decor.png",
        "composited": REPO_ROOT / "wireframes" / "composited" / f"card_{tag}_dashboard_composited.png",
        "final": REPO_ROOT / f"card_{tag}_dashboard_final.png",
    }


def stage_preview() -> None:
    preview_dashboard_bboxes.main()
    print("\n>>> CHECKPOINT: inspect wireframes/dashboard_geometry_previews/ before running `fill`. <<<")


def stage_fill(card_id: int) -> dict:
    p = _paths(card_id)
    card = load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    boxes, chart_data = fill_dashboard_content.fill_dashboard_content(
        card["facts"], card["key_stat"], card["topic"], card_id)
    p["filled"].write_text(json.dumps(boxes, indent=2))
    p["chart_data"].write_text(json.dumps(chart_data, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("step_icon_"))
    print(f"saved {p['filled']}  ({len(boxes)} boxes, {n} steps)")
    print(f"saved {p['chart_data']}")
    return {"topic": card["topic"], "n_steps": n}


def stage_background(card_id: int, manifest: dict) -> Path:
    p = _paths(card_id)
    card = load_card_facts(card_id, REPO_ROOT / "infograph_plan_v3.json")
    bg_path = pick_background.pick_background(card["topic"])
    manifest["background"] = str(bg_path)
    p["manifest"].write_text(json.dumps(manifest, indent=2))
    return bg_path


def stage_chart(card_id: int, background: Path) -> dict:
    from generate_chart import generate_chart, generate_donut_chart, generate_growth_chart, generate_line_chart
    p = _paths(card_id)
    chart_data = json.loads(p["chart_data"].read_text())
    color = composite_dashboard._ICON_COLOR

    line = chart_data["line"]
    generate_line_chart("", line["categories"], line["values"], p["chart_0"],
                         width_px=670, height_px=159, color=color,
                         value_labels=line.get("value_labels"), multicolor=True)

    chart_2 = chart_data["chart_2"]
    chart_type = chart_2["type"]
    if chart_type == "donut":
        labels = [sl["label"] for sl in chart_2["slices"]]
        values = [sl["value"] for sl in chart_2["slices"]]
        generate_donut_chart(labels, values, composite_dashboard.DONUT_COLORS, p["chart_1"],
                              width_px=220, height_px=220)
    elif chart_type == "bar":
        generate_chart("", chart_2["categories"], chart_2["values"], p["chart_1"],
                        width_px=220, height_px=220, color=color)
    elif chart_type == "growth":
        generate_growth_chart(chart_2["before_value"], chart_2["after_value"],
                               chart_2["before_label"], chart_2["after_label"],
                               chart_2["delta_label"], p["chart_1"],
                               width_px=220, height_px=220, color=color)
    else:
        raise ValueError(f"unknown chart_2 type {chart_type!r}")

    chart_paths = {"graph_0": p["chart_0"], "graph_1": p["chart_1"]}
    print(f"saved {p['chart_0']}, {p['chart_1']}")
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


def stage_decor(card_id: int, backend: str = "handoff") -> Path | None:
    """Diffuse the two closing-banner bookend washes (one image, mirrored at
    composite time; role banner_decor_left/right).

    Runs on FLUX.1-schnell like the icons, but as its own call: it is a wide
    scene, not a square centered object, so it cannot join the icon batch."""
    from generate_decor import generate_card_decor

    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    if backend != "cuda":
        print("\n>>> MANUAL HANDOFF: on the GPU box, run generate_decor.py's "
              f"generate_card_decor() for card {card_id:02d} and copy the "
              f"card_*_banner_decor.png into {p['icon_dir']}/ <<<\n")
        return None

    written = generate_card_decor(boxes, p["icon_dir"], f"{card_id:02d}")
    return written[0] if written else None


def stage_composite(card_id: int, background: Path, chart_paths: dict) -> Path:
    p = _paths(card_id)
    boxes = json.loads(p["filled"].read_text())
    composite_dashboard.composite_dashboard(
        boxes, background, chart_paths, p["icon_dir"], f"{card_id:02d}", p["composited"])
    return p["composited"]


def stage_render(card_id: int) -> Path:
    p = _paths(card_id)
    render_text_dashboard.render_text_dashboard(p["composited"], p["filled"], p["final"])
    return p["final"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--stage", required=True,
                     choices=["preview", "fill", "background", "chart",
                              "icons", "decor", "composite", "render", "all"])
    ap.add_argument("--icon-backend", default="handoff", choices=["handoff", "mflux", "cuda"])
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
        chart_paths = {"graph_0": p["chart_0"], "graph_1": p["chart_1"]}
        stage_composite(args.card_id, bg, chart_paths)
        return
    if args.stage == "render":
        stage_render(args.card_id)
        return

    if args.stage == "all":
        manifest = stage_fill(args.card_id)
        bg = stage_background(args.card_id, manifest)
        chart_paths = stage_chart(args.card_id, bg)
        # icons then decor, SEQUENTIALLY: both run on the one FLUX.1-schnell
        # pipeline, and two concurrent pipe(...) calls against a single diffusers
        # pipeline are not safe, so these must not overlap.
        stage_icons(args.card_id, args.icon_backend)
        stage_decor(args.card_id, args.icon_backend)
        stage_composite(args.card_id, bg, chart_paths)
        out = stage_render(args.card_id)
        print(f"\npipeline complete: {out}")


if __name__ == "__main__":
    main()
