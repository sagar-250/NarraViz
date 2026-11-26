# Tree template (branching milestone timeline)

Calibrated from `card_05.png` (Hilton's Employee Development & Innovations)
via **Gemini Robotics-ER 1.6** grounding. A numbered corner badge + title
block, a horizontal timeline of N milestones (icon above the line, ring dot
marker on it, title + detail below), each milestone branching down into a
variable number of children (icon + subheading + text), and a solid **colored
closing banner** (gold heading + white body over a deep accent-colored band).

This is the template's own pipeline; it reuses the workspace's shared modules
in `../common/` and matches the other templates' conventions -- **only the
geometry** was ported from the standalone `tree_template_full.zip` bundle. The
icon rendering (natural-color cut-out in a drawn ring badge, via
`icon_fill.fit_icon_to_box`), text placement (`render_text_04_white` helpers +
per-group uniform sizing), accent plumbing (`accent_color.py`) and icon
generation (`generate_icons_04_schnell.py`) are all the current in-workspace
versions, not the zip's.

## Supported variants
2 or 3 top-layer nodes, each with 2 or 3 children -- i.e. `children_counts`
is a length-2-or-3 list of 2s and 3s (12 combinations, all verified
overlap-free by `tree_geometry.py`'s `__main__` self-check). A node with 2
children gets wider subheading/text boxes than a 3-child node in the same
card; the 2-node variant pulls its parents inward with wider boxes. The
content-fill stage lets the model choose the step count and each step's own
child count within those ranges.

## Files
```
tree_geometry.py            parametric layout (the piece taken from the zip)
preview_tree_bboxes.py      bbox wireframes for a few configs + the card_05 reference
fill_tree_content.py        facts.json -> filled boxes (LLM content-fill)
composite_tree.py           spine + connectors + ring badges + icons + banner band + badge
render_text_tree.py         draws all text on top of the composite
run_tree_pipeline.py        staged orchestrator (geometry|preview|fill|background|icons|composite|render|all)
generate_card_full.py  single-process schnell-everywhere driver (white canvas)
card_05_boxes_raw.json      raw Robotics-ER detections (feeds load_handplaced_reference)
card_05_overlay.png         QA: those detections drawn on the real card
```
The pipeline modules find the repo root via `Path(__file__).parent.parent.parent`,
so `template/tree`, `template/common`, `fonts/`, and `backgrounds/` must stay
in these relative positions (see `../../README_GPU_HANDOFF.md`).

## Run it
```bash
cd template/tree

# 1. eyeball the geometry first
python3 tree_geometry.py                                   # overlap self-check
python3 run_tree_pipeline.py --card-id 0 --stage preview   # bbox wireframes -> CHECKPOINT

# 2a. staged pipeline (facts from infograph_plan_v3.json, or --facts-json/--facts-index)
python3 run_tree_pipeline.py --card-id 0 --stage all --icon-backend cuda

# 2b. single-process schnell-everywhere driver (white canvas, colored banner)
python3 generate_card_full.py --card-id 0 --color navy \
    --facts-json ../../infographic_pipeline/runs/<run>/facts/<run>_facts.json --facts-index 1
```

`--color` (navy|emerald|burgundy|charcoal) tints the closing banner band and
the numbered corner badge via the background filename's `__<color>` suffix.

`--icon-backend`: `cuda` (in-process FLUX.1-schnell on this box), `mflux`
(local Apple-Silicon), or `handoff` (default -- dumps the icon jobs + prints
the exact GPU-box command, then copy `icons/card_<id>_*.png` back).

Forced from the orchestrator (like `hero`, it isn't in extraction's
`CARD_TEMPLATES`):
```bash
python3 run_lightweight_pipeline.py ... --facts-index 1 --template tree
```

## Requirements
- `pip install -r ../../requirements.txt`
- `.env` at the repo root with the LLM proxy creds `llm_client.py` expects
  (for `fill`/`background`). Icon generation via `generate_icons_04_schnell.py`
  needs no `.env` -- only a filled boxes JSON and CUDA.
