# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Two related-but-separable systems living side by side:

1. **`infographic_pipeline/`** — self-contained doc → infographic *content* pipeline: raw
   markdown docs → topic clustering → grounded fact extraction → per-card layout/image
   prompts. Pure CPU/LLM work (no GPU needed except for the final image render step it can
   optionally call into).
2. **Top-level `template/` pipelines** — turn one card's facts into a finished PNG: LLM
   content-fill → background image (diffusion or VLM-picked) → icon generation (the only
   GPU-bound step) → composite → text render. Five templates: `hub`, `timeline`,
   `comparison`, `dashboard`, `hero`.

`run_lightweight_pipeline.py` (top-level) chains both: clustering+extraction (CPU) runs while
FLUX.2-klein-9B loads on the GPU in the background, then renders the chosen card once
extraction finishes — hiding model-load latency inside the extraction window.

This is a GPU-cloud **handoff** working directory, not a packaged library: no
tests-as-CI, lots of dated experiment output (`card_*.png`, `icons_klein9b_cell*/`,
`gated_test_output/*/timing*.json`) sitting next to the actual pipeline code at the repo
root. Read `README_GPU_HANDOFF.md` first — it documents which relative-path assumptions
scripts make and what to copy to a fresh GPU box.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in LITELLM_API_KEY (or OPENAI_API_KEY) + OPENAI_ENDPOINT
```

`.env` at the repo root is read by `llm_client.py` (content-fill, background-pick calls) and
by `infographic_pipeline`'s `.env`-loading in `run_lightweight_pipeline.py`. Icon generation via
`generate_icons_04_schnell.py` does **not** call the LLM at all — it only needs a filled boxes
JSON and downloads FLUX.1-schnell from HF on first run, so it works without `.env` if you
already have that JSON.

There is no test suite or lint config in this repo. Ad hoc `test_*.py` scripts at the repo
root (e.g. `test_bg_after_render_whitemask_klein4b.py`) are one-off manual visual checks, not
an automated suite — run them individually and inspect the resulting PNG.

## Running the template pipelines

Each template directory (`template/hub`, `template/timeline`, `template/comparison`,
`template/dashboard`, `template/hero`) has its own `run_<template>_pipeline.py` with a
`--stage` argument. Stages are consistent across templates:

```
geometry   -> preview (CHECKPOINT: inspect wireframes/<template>_geometry_previews/ before
              trusting fill) -> fill -> background -> icon-jobs -> composite -> render
all        -> runs {fill, background} concurrently, then {icon-jobs, draft composite+render}
              concurrently, then a final composite+render (does NOT include the preview
              checkpoint -- run it once separately and eyeball the layout first)
```

```bash
cd template/hub
python3 run_hub_pipeline.py --card-id 4 --stage all
```

`--icon-backend` controls where icon generation happens:
- `handoff` (default) — dumps `card_<id>_icon_jobs.json` and prints the exact command to run
  on a separate GPU box, then copy `icons/card_<id>_*.png` back.
- `cuda` — generate in-process via `generate_icons_04_schnell.py` (needs local CUDA).
- `mflux` — generate locally via MLX/`mflux-generate` (Mac only, not usable on the GPU box).

Card facts come from either `infograph_plan_v3.json` (default, hand-authored per-card facts)
or `--facts-json <path> --facts-index N` to pull straight from an
`infographic_pipeline`-produced `*_facts.json` (`infographics[].index == N`).

### Shared modules (`template/common/`)

- `generate_icons_04_schnell.py` — the only GPU-bound piece of the template pipelines
  (`diffusers.FluxPipeline` on CUDA). `generate_icons_mflux.py` is its Mac/MLX equivalent —
  kept for reference/diffing, not runnable on the GPU box.
- `pick_background.py` / `fill_*_content.py` — go through `llm_client.py` (LiteLLM proxy),
  need `.env`.
- `card_facts.py`, `accent_color.py`, `spoke_palette.py`, `render_text_04_white.py`,
  `generate_chart.py`, `content_mask.py`, `connector_lines.py`, `panel_fill.py`,
  `icon_fill.py` — plain CPU/PIL/matplotlib, no GPU or network dependency.

### The `generate_card_full.py` variant (per template)

Each template also has a `generate_card_full.py` — a faster, single-process
alternative to the multi-stage `run_<template>_pipeline.py` flow, built around FLUX.2-klein
(via `standalone_gated_klein_icons.py`) instead of FLUX.1-schnell:

- **Stage 1** (concurrent): LLM content-fill *and* Klein9B background diffusion against a
  blank canvas run at the same time on the one already-loaded pipe — background gen needs
  zero information from the fill call because it uses the union ("superset") content mask
  across every possible layout variant (e.g. hub's n=5..8 spoke counts).
- **Stage 2** (concurrent, same loaded pipe): batched icon-gen (one diffusion call, all icons
  as a batch) *and* text-render onto the Stage-1 background, in a forked process (not a
  thread — a GIL-holding icon-gen loop was found to starve a threaded text-render).
- **Stage 3**: composite (paste icons + draw connectors/arrows) on top of the text+bg canvas.

The two standalone gated-icon scripts (`standalone_gated_klein_icons.py` for FLUX.2-klein,
`standalone_gated_schnell_icons.py` for FLUX.1-schnell) generate N icons in a **single**
diffusion forward pass by tiling them on one grid canvas and confining each to its own cell
via a per-region additive attention bias (+ optional latent-freeze masking) — this is what
makes batched multi-icon generation fast. Both are intentionally self-contained, single-file,
no-project-imports scripts meant to be copied alone to a fresh GPU box.

Background-color plumbing is filename-based, not pixel-sampled: `composite_*.py` derives the
accent color for arrows/connectors from the `__<color>` suffix on the background PNG's
filename (see `accent_color.py`), so any canvas passed through the pipeline must keep that
suffix.

## Running `infographic_pipeline`

Fully documented in `infographic_pipeline/README.md`; the short version:

```bash
# full pipeline: docs -> cluster -> facts
python -m infographic_pipeline.run_pipeline --input path/to/docs/ --output-dir runs/mydoc

# Stage 3: fact sheet -> layout/image prompts -> images (gpt-image-2)
python -m infographic_pipeline.design.run --facts-json runs/mydoc/facts/mydoc_facts.json --out-dir runs/mydoc/design

# no-ground-truth intrinsic eval
python -m infographic_pipeline.eval.run_all --run-dir runs/mydoc
```

Credentials for this half come from `.env` (repo root) or `infographic_pipeline/.env`, with
`OPENAI_EMBEDDING_MODEL` shared between the clustering and extraction stages so both live in
one embedding space (`infographic_pipeline/config/settings.py`). `--run-rel` (default
`clustering/hdbscan/mcs5_ms3.json`) selects which clustering variant feeds extraction.

Stage boundaries: **clustering** (`clustering_stage/run.py`) is VLM captioning + chunking +
embeddings + UMAP + 6 clustering algorithms, all subprocessed out (CPU/VLM only, no GPU).
**Extraction** (`extraction/`) designs ≤5 cards from cluster briefs, gates clusters, quality-
filters chunks, and extracts exactly 10 grounded facts per card — runs in-process. **Design**
(`design/`) has two paths: Path 1 (default) goes fact-sheet → `layout_design.json` →
per-card image prompts → rendered PNGs; Path 2 (`run_combined.py`, opt-in) merges extraction
and design into one LLM call per card straight from the clustered chunks, forcing per-card
chunk differentiation so cards don't share a pool.

## Cross-cutting conventions

- **Path resolution**: scripts locate the repo root via `Path(__file__).parent[.parent...]`
  chains, *not* an installed-package or env-var mechanism — moving a file relative to its
  siblings breaks these. `README_GPU_HANDOFF.md` documents exactly which relative layout must
  be preserved when copying a subset of this repo to a GPU box.
- **LLM access**: all LLM/VLM calls funnel through `llm_client.py`'s `LLMClient`, which talks
  to a LiteLLM proxy (not the OpenAI API directly). It reads the key from `.env` next to
  itself, falling back to `environment_variables.json` or bare env vars. Don't add a second,
  parallel LLM-client path — extend `LLMClient` instead.
- **Icon generation is the only GPU-bound stage.** Everything else (geometry, compositing,
  chart rendering, text rendering, clustering, extraction) is plain CPU work and can run
  anywhere — keep it that way when adding new stages.
- Output PNGs are regeneratable artifacts, not source — the repo root is cluttered with
  timestamped `card_*.png` / `icons_klein9b_cell*/` / `gated_test_output/*/timing*.json` from
  prior benchmark runs. Don't treat these as fixtures; don't be surprised they exist.
