# Infographic / Card-Deck Eval Suite

Standalone package: everything needed to run the two eval pipelines, nothing
else (no sample data, no experiment scripts, no test-fixture generators).

## Contents

```
infographic_eval/     per-card bbox-based metrics (geometry, density, readability, flow, rendering, groups)
card_deck_eval/        LLM-judged deck-level suite (prompt adherence, visual consistency, BizGen holistic judge)
scripts/                box-detection CLIs that produce the *_boxes.json input infographic_eval consumes
evaluate_card.py         entry point: run infographic_eval on one card
evaluate_card_deck.py     entry point: run both suites on a rendered deck
requirements.txt
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install tesseract   # system binary pytesseract shells out to (rendering.py's font-size checks)
```

Create a `.env` file **next to this README** (i.e. at the package root — `infographic_eval/llm_client.py`
looks one directory up from itself, which lands here):

```
LITELLM_API_KEY=...
# or: OPENAI_API_KEY=...
# needed by scripts/detect_boxes_er.py and scripts/gemini_robotics_er.py:
GEMINI_API_KEY=...
```

`infographic_eval/llm_client.py` routes every text/vision LLM call through a hardcoded
internal proxy endpoint (see `_ENDPOINT` at the top of that file). If you don't have
network access to that proxy, point `_ENDPOINT` at your own OpenAI-compatible endpoint
before running anything.

## 1. Get a `card_XX_boxes.json` for each card image

`infographic_eval` needs, per card, a VLM-grounded boxes file: a flat JSON list of
`{"box_2d": [y1, x1, y2, x2], "label": "type: content"}` on a 0–1000 normalized scale.
If you don't already have one, generate it:

```bash
# gemini-2.5-pro via the LiteLLM proxy (text + icon + image + graph + combined categories)
python3 scripts/detect_boxes.py path/to/card_02.png
# -> writes card_02_boxes.json and card_02_boxes.png (color-coded overlay for QA) next to the image

# OR: Gemini Robotics-ER 1.6 direct (heading/subheading/text/icon/graph/step categories,
# deliberately coarser-grained, better for timeline-style cards)
python3 scripts/detect_boxes_er.py path/to/card_04.png
```

`evaluate_card_deck.py` can also do this on demand per card (see below), so this step
is only needed if you want to run `evaluate_card.py` standalone or inspect the boxes first.

## 2. Evaluate one card

```bash
python3 evaluate_card.py card_02_boxes.json card_02.png --out card_02_report.json
```

Runs geometry, density, readability, flow (semantic reading-order + topic-set
cohesion, via an LLM call), groups, and rendering metrics; writes one JSON report.

Add `--render-flags card_02_flow_flags.png` to also save an overlay per flagged
flow (visit-order badges on the card + a schematic flowchart panel below it,
green/red hops) — only produced when `flow` actually flags a transition.

## 3. Evaluate a full rendered deck

```bash
python3 evaluate_card_deck.py \
    /path/to/layout_images_dir \
    /path/to/layout_design_spec.json \
    --out deck_report.json
```

`layout_images_dir` holds rendered `card_NN.png` files; `layout_design_spec.json` is
the sibling planner spec with a `"sections"` list. This runs, in parallel:

- `card_deck_eval` (LLM-judged): prompt adherence, visual consistency, BizGen holistic judge
- `infographic_eval` (bbox-based), per card — generates each card's `*_boxes.json` via a
  VLM grounding pass automatically if one doesn't already exist next to the image
  (pass `--force-detect` to regenerate even if one does)

Both results are merged into one report, with the bbox suite under `"bbox_eval"`.

Other flags: `--model` (vision model for the LLM-judged suite, default `gpt-4.1`),
`--card-workers` (per-evaluator card parallelism, default 4).

## Notes

- `infographic_eval`'s `semantics.py`, `hierarchy.py`, `fidelity.py`, and `report.py`
  described in the project's design doc are **not implemented** — only geometry,
  density, readability, flow, groups, and rendering run today.
- Keep raw per-module sub-scores if you post-process these reports; there is no
  single aggregate composite score yet.
