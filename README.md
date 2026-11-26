# NarraViz

**Turn a pile of documents into a narrative infographic deck: a hero cover plus a set of grounded content cards.**

NarraViz reads raw documents, finds the topics worth visualising, extracts grounded facts for each card, and renders the deck in one of two ways:

| Mode | How it renders | Runs on | Trade-off |
|---|---|---|---|
| **Lightweight (local diffusion)** | Deterministic layout templates. An LLM fills each template's content; FLUX diffusion generates every icon in one batched forward pass; then composite and text render. | Your own GPU (FLUX.1-schnell / FLUX.2-klein-9B) | Fast, local, no per-image API cost. Text is pixel-exact because it is drawn, not generated. Quality is comparable to the API path. |
| **GPT-image-2 (API)** | An LLM designs each card (archetype, layout, style), then gpt-image-2 renders it end to end. | OpenAI-compatible API | Freer, more illustrative layouts, at per-image API cost. |

Both modes share the same front half (clustering and fact extraction) and are scored by the same **[ground-truth-free evaluation suite](#evaluation-suite)**. It covers document → facts (coverage, diversity, importance, faithfulness, coherence, redundancy) and facts → image (prompt adherence, visual consistency, holistic quality, and bbox-based layout/readability).

---

## Demo video

[![NarraViz demo video: documents in, infographic deck out](docs/media/demo_poster.jpg)](docs/media/narraviz_demo.mp4)

**[▶ Watch the 2:45 demo](docs/media/narraviz_demo.mp4)**. It covers:

1. **Documents → deck.** Ten Hilton documents are uploaded. The video then shows each stage on the real run: VLM captioning and section-aware chunking (171 chunks); embeddings, UMAP and HDBSCAN (13 topic clusters); card planning with the quality-aware cluster gate; grounded fact extraction (42 facts, each linked to its source chunk); and rendering of the hero cover plus five cards.
2. **Hero ↔ cards navigation.** Each topic on the hero cover glows on hover and zooms into its card on click. Clicking the empty space around a card zooms back out to the cover.
3. **Lightweight deck, live editing.** Icons, text and charts are separate layers. An icon is regenerated from a new prompt ("globe with cash") and replaced in place, and a heading is edited inline.

In the video the GPT-image-2 mode is labelled *Normal infographic generation*. The interactive editor shown in the video is not in this repository yet (see [Roadmap](#roadmap)), and its icon regeneration is simulated with already-generated FLUX icons.

---

## Samples

The same Hilton travel-demand source set, rendered by each mode (1536×1024).

| | Lightweight (local diffusion) | GPT-image-2 (API) |
|---|---|---|
| Hero cover | ![](samples/lightweight_diffusion/00_hero_cover.png) | ![](samples/gpt_image_2/card_00.png) |
| Card 1 | ![](samples/lightweight_diffusion/01_timeline_model_shift.png) | ![](samples/gpt_image_2/card_01.png) |
| Card 2 | ![](samples/lightweight_diffusion/02_comparison_hilton_decade.png) | ![](samples/gpt_image_2/card_02.png) |
| Card 3 | ![](samples/lightweight_diffusion/03_hub_demand_surge.png) | ![](samples/gpt_image_2/card_03.png) |
| Card 4 | ![](samples/lightweight_diffusion/04_dashboard_growth_engine.png) | ![](samples/gpt_image_2/card_04.png) |
| Card 5 | ![](samples/lightweight_diffusion/05_hub_global_expansion.png) | ![](samples/gpt_image_2/card_05.png) |

---

## Architecture

```mermaid
flowchart TD
    D["Raw documents"] --> C

    subgraph S1["Stage 1 · Clustering (infographic_pipeline/clustering_stage)"]
        C["VLM captioning → chunking → embeddings → UMAP<br/>→ HDBSCAN / k-means / GMM / Leiden / spectral / agglomerative"]
    end

    C --> E
    subgraph S2["Stage 2 · Extraction (infographic_pipeline/extraction)"]
        E["Design up to 5 cards from cluster briefs → gate clusters<br/>→ quality-filter chunks → 10 grounded facts per card<br/>+ template choice per card"]
    end

    E --> F[("facts.json")]

    F --> L
    F --> G

    subgraph LW["Mode A · Lightweight local diffusion (template/ + run_lightweight_pipeline.py)"]
        L["Per-card template: hub · timeline · comparison · dashboard · seq · tree<br/>+ hero cover"] --> L1["LLM content-fill into template geometry"]
        L1 --> L2["Batched gated-attention icon generation<br/>FLUX.1-schnell, one forward pass for all icons<br/>optional FLUX.2-klein-9B background"]
        L2 --> L3["Composite: icons, charts, connectors, ribbons"]
        L3 --> L4["Text render: fit-to-box, exact fonts"]
    end

    subgraph GP["Mode B · GPT-image-2 (infographic_pipeline/design)"]
        G["Layout design: global style + per-card archetype"] --> G1["Hero cover designed AFTER all cards<br/>one teaser per card"]
        G1 --> G2["Per-card image prompts"] --> G3["gpt-image-2 render"]
    end

    L4 --> O["Infographic deck PNGs"]
    G3 --> O

    O --> V
    F --> V
    D --> V
    subgraph EV["Eval suite (infographic_pipeline/eval)"]
        V["Clustering metrics · fact-sheet intrinsic metrics<br/>doc→fact: 6 metrics · prompt→image: LLM-judged + bbox geometry"]
    end
```

### Hero cover and the cards after it
The deck is a narrative, not a set of unrelated slides. The **hero cover** is built from the content cards after they exist:
- In the GPT-image-2 path, `infographic_pipeline/design/layout_designer.py` writes the hero *after* every card is designed. It works from a digest of each finished card's grounded content and gives the cover one teaser per card.
- In the lightweight path, `run_lightweight_pipeline.py` always renders one hero cover first, using the headline card's facts (`--hero-index`). Its spokes mirror the content cards that follow, in deck order.

The cover therefore works as a visual index into the rest of the deck.

### Why the lightweight path is fast
- **One diffusion call for all icons.** `standalone_gated_*_icons.py` tiles N icons on one canvas and confines each to its own cell with a per-region additive attention bias, plus optional latent-freeze masking. A card's whole icon set comes out of a single forward pass.
- **Stage overlap.** LLM content-fill and background diffusion run concurrently: the background uses the union content mask across all layout variants, so it needs nothing from the fill. Icon generation and text render also overlap, in a separate process.
- **One subprocess per card, one GPU each.** With several GPUs, cards render in parallel through `CUDA_VISIBLE_DEVICES`.
- **Drawn text.** Text is drawn, not diffused, so numbers and names are always legible and exact.

See [`PIPELINE_AND_ICONS.md`](PIPELINE_AND_ICONS.md) for the full technical write-up.

---

## Repository layout

```
.
├── run_lightweight_pipeline.py        # end-to-end Mode A: docs -> clusters -> facts -> rendered deck
├── run_lightweight_pipeline_fast.py   # faster variant: single-call card design + RAG facts (no fact-extraction call)
├── standalone_gated_klein_icons.py    # batched gated-attention icon/bg generation, FLUX.2-klein
├── standalone_gated_schnell_icons.py  # same technique on FLUX.1-schnell (self-contained, copy-to-GPU-box)
├── llm_client.py                      # single OpenAI-compatible client used by all template LLM calls
├── infograph_plan_v3.json             # default hand-authored card plan (template pipelines' --plan)
├── template/
│   ├── common/                        # shared: icon gen, charts, palettes, masks, text render, bg prompts
│   └── hero/ hub/ timeline/ comparison/ dashboard/ seq/ tree/
│         <t>_geometry.py              # layout geometry
│         fill_<t>_content.py          # LLM content fill
│         composite_<t>.py             # icons + charts + connectors
│         render_text_<t>.py           # fit-to-box text render
│         generate_card_full.py        # single-process fast path (used by run_lightweight_pipeline)
│         run_<t>_pipeline.py          # staged path: geometry → preview → fill → background → icons → composite → render
│         assets/                      # ribbons, banners, connectors
├── infographic_pipeline/
│   ├── run_pipeline.py                # docs -> cluster -> facts
│   ├── clustering_stage/              # Stage 1
│   ├── extraction/                    # Stage 2
│   ├── design/                        # Mode B: layout design + gpt-image-2 rendering
│   └── eval/                          # evaluation suite
│         run_all.py                   #   intrinsic clustering + fact-sheet metrics
│         combined.py                  #   one command: doc->fact + prompt->image, merged report
│         fact_eval/                   #   6 doc->fact metrics
│         eval_suite/                  #   LLM-judged deck eval + bbox per-card eval
├── fonts/                             # OpenSans, Playfair Display (+ Arial, user-supplied)
├── backgrounds/_blank_white.png
└── samples/                           # showcase output from both modes
```

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # fill in OPENAI_API_KEY (or LITELLM_API_KEY) + OPENAI_ENDPOINT
```

- **Credentials.** All LLM, VLM, embedding and image calls go to an OpenAI-compatible endpoint, either a LiteLLM proxy or the OpenAI API itself, configured by `OPENAI_ENDPOINT`. `infographic_pipeline/` also reads `infographic_pipeline/.env` if present.
- **Fonts.** The templates use Arial Bold/Regular, which can't be redistributed. Copy `Arial-Bold.ttf` and `Arial-Regular.ttf` into `fonts/`. OpenSans and Playfair Display (OFL) are included.
- **GPU (Mode A only).** Needs a CUDA GPU. FLUX weights download from Hugging Face on first run (set `HF_HOME` to choose where). FLUX.2-klein needs `diffusers==0.39.0`. See [`README_GPU_HANDOFF.md`](README_GPU_HANDOFF.md) for moving a subset of the repo to a fresh GPU box.

---

## Usage

### Mode A: lightweight local diffusion (full deck)
```bash
python run_lightweight_pipeline.py \
    --input path/to/docs/ --output-dir runs/mydoc
#   --skip-clustering            reuse runs/mydoc/cluster/
#   --hero-index N               which card's facts headline the hero cover
#   --color navy --design ...    override the LLM-picked palette / background style
#   --template hub               force one template for every content card
#   --gpus 2                     cap parallel card renders
```

A single card through the staged template pipeline or the single-process fast path:
```bash
cd template/hub
python run_hub_pipeline.py --card-id 4 --stage all
python generate_card_full.py --card-id 4 --facts-json ../../runs/mydoc/facts/mydoc_facts.json --facts-index 1
```

### Mode B: GPT-image-2
```bash
# docs -> clusters -> grounded facts
python -m infographic_pipeline.run_pipeline --input path/to/docs/ --output-dir runs/mydoc

# facts -> layout design -> image prompts -> gpt-image-2 cards (incl. hero cover)
python -m infographic_pipeline.design.run \
    --facts-json runs/mydoc/facts/mydoc_facts.json --out-dir runs/mydoc/design
#   --skip-render  prompts only    --no-hero  drop the cover

# opt-in: merged extract+design, one call per card straight from the clusters
python -m infographic_pipeline.design.run_combined \
    --clustered-dir runs/mydoc/cluster --out-dir runs/mydoc/design_combined
```

### Evaluation
See [Evaluation suite](#evaluation-suite) below.

---

## Evaluation suite

NarraViz evaluates the whole generation path without ground truth: from the source documents to the fact sheet, and from the fact sheet to the rendered cards. Both generation modes are scored the same way, so the lightweight and GPT-image-2 decks can be compared directly. Everything lives in [`infographic_pipeline/eval/`](infographic_pipeline/eval/).

| Layer | Question | Module |
|---|---|---|
| Pipeline health | Are the clusters and the extracted fact sheet well formed? | `eval/run_all.py` |
| Document → facts | Are the facts faithful, important, diverse and well ordered relative to the source? | `eval/fact_eval/` |
| Facts/prompt → image | Does each rendered card match its spec, read well, and fit the deck? | `eval/eval_suite/` |

`eval/combined.py` runs the last two layers in one command and merges them into `runs/<doc>/eval/combined_eval.json`. If a run has no fact sheet (the merged extract+design path), `derive_facts.py` first recovers one from the layout with an LLM call. That way every variant gets the same document → facts scoring.

### 1. Pipeline health (`run_all`: no LLM, no ground truth)
- **Clustering:** internal metrics such as silhouette, Davies–Bouldin, Calinski–Harabasz, and intra- vs inter-cluster similarity.
- **Fact sheet:**
  - fact count and how evenly facts spread across cards
  - grounding rate (facts with valid `source_chunk_ids`)
  - chunks per card
  - clusters covered

### 2. Document → facts (`fact_eval`: 6 metrics)
The source is split into sentence units. Tables are linearised one row per unit with the header row prepended, so numeric facts stay groundable. Units and facts are embedded, and a sliding-window similarity lets a fact be supported by a short span of sentences rather than a single one.

| Metric | What it measures | How |
|---|---|---|
| **Coverage** | How much of the source the fact sheet captures (recall) | Embedding coverage over source units; LLM importance-weighted recall of source claims; source-topic coverage |
| **Diversity** | Whether each piece of source information is covered once rather than repeatedly | Embedding spread; LLM topic-spread; source-topic diversity |
| **Importance** | Which source content matters, used to weight coverage and diversity | Importance signal over source units, giving importance-aware coverage and diversity |
| **Faithfulness** | Whether every fact is grounded (no hallucination) | FActScore/RAGAS-style: hybrid dense + number/lexical retrieval (top-10) from **raw** source sentences → LLM judge (SUPPORTED / PARTIAL / UNSUPPORTED) with a mandatory verbatim quote. Unsupported facts are flagged first in `faithfulness_log.md`. |
| **Coherence** | Whether the cards form a deliberate narrative rather than an interchangeable bag | Perturbation tests: card reinsertion and adjacent-swap win-rate (which also localises weak boundaries); discourse-relation labels and a transition rubric per boundary; embedding flow signals; source-order agreement |
| **Redundancy** | Whether facts repeat each other | High-cosine fact pairs → LLM labels DUPLICATE / SUBSUMES / OVERLAPS / DISTINCT; DPP log-det volume; self-BLEU |

No metric asks an LLM to "rate 1–10". Each one is objective (perturbation or retrieval), pairwise, or localised to a specific fact or boundary. See [`fact_eval/EVAL_SUITE.md`](infographic_pipeline/eval/fact_eval/EVAL_SUITE.md) for a full write-up of every method and its design rationale.

### 3. Facts/prompt → image (`eval_suite`)
**Deck-level, LLM-judged** (`card_deck_eval`, always runs):
- **Prompt adherence:** does each card render what its spec asked for (content fidelity, layout, icons/text, relevance)?
- **Visual consistency:** do the cards share one coherent style across the deck?
- **BizGen holistic judge:** an overall infographic-quality rubric.

**Per-card, bbox-based** (`infographic_eval`):
- **Element detection.** A VLM grounding pass detects every text, icon, image and chart box on the card. It needs `GEMINI_API_KEY` for the Gemini detectors.
- **Metrics computed on those boxes:**
  - geometry: alignment, overlap, margins
  - density
  - readability (OCR font-size checks via tesseract)
  - semantic reading-order flow, with optional flagged-hop overlays
  - group cohesion
  - rendering quality

This half is skipped cleanly if tesseract or Gemini isn't available, and the LLM-judged half still runs.

### Running it
```bash
# quick intrinsic metrics (no ground truth, no LLM): clustering + fact sheet
python -m infographic_pipeline.eval.run_all --run-dir runs/mydoc

# full suite: doc->fact (6 metrics) + prompt->image (LLM-judged + bbox)
python -m infographic_pipeline.eval.combined \
    --run-dir runs/mydoc --source path/to/docs/ \
    [--variant design|design_combined] [--skip-image] [--skip-doc] [--image-model gpt-4.1]

# evaluate any rendered deck directly against its layout spec
python infographic_pipeline/eval/eval_suite/evaluate_card_deck.py \
    runs/mydoc/design runs/mydoc/design/layout_design.json --out deck_report.json
```

---

## Roadmap

- **Interactive deck editor** (coming soon): edit a lightweight-generated card in the browser. Planned features:
  - drag, resize and edit text
  - regenerate a single diffusion icon live
  - navigate from the hero cover's teasers to the matching cards
